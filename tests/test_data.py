import numpy as np
import pandas as pd
import pytest
import torch

from jazzloop import guard
from jazzloop.corpus import NoteStore, TokenStore
from jazzloop.data import (JazzWindows, PretrainStream, collate_eval, eval_windows, fixed_subset,
                           jazz_step_batches, step_batches, steps_per_epoch)
from jazzloop.notes import NOTE_DTYPE


def _token_store(d, lengths, splits=None):
    ids = []
    base = 0
    for n in lengths:
        ids.append(np.arange(base, base + n, dtype=np.uint16))  # globally unique values: token == original position
        base += n
    pieces = pd.DataFrame({"split": splits or ["train"] * len(lengths)})
    TokenStore.write(d, ids, pieces)
    return TokenStore(d)


def _piece(n, seed):
    rng = np.random.default_rng(seed)
    a = np.zeros(n, dtype=NOTE_DTYPE)
    a["onset_ms"] = np.cumsum(rng.integers(20, 300, n))
    a["onset_ms"] -= a["onset_ms"][0]
    a["dur_ms"] = rng.integers(50, 800, n)
    a["pitch"] = rng.integers(30, 100, n)
    a["vel"] = rng.integers(30, 110, n)
    return a


def _note_store(d, sizes, splits=None):
    pieces = pd.DataFrame({"split": splits or ["train"] * len(sizes)})
    NoteStore.write(d, pieces, [_piece(n, i) for i, n in enumerate(sizes)])
    return NoteStore(d)


@pytest.fixture
def pre_store(tmp_path):
    return _token_store(tmp_path / "t", [7000, 123, 20000, 9000, 14000])  # 50,123 tokens


def test_pretrain_coverage(pre_store):
    L, seed = 64, 7
    s = PretrainStream(pre_store, np.ones(5, dtype=bool), seq_len=L, seed=seed)
    assert s.n_windows == (50123 - 1) // L
    stream = np.concatenate([pre_store.get(i) for i in np.random.default_rng(seed).permutation(5)]).astype(np.int64)
    wins = [s.window(k) for k in range(s.n_windows)]
    assert all(w.shape == (L + 1,) and w.dtype == np.int64 for w in wins)
    targets = np.concatenate([w[1:] for w in wins])
    assert len(targets) == s.n_windows * L and len(np.unique(targets)) == len(targets)  # each target once
    assert set(targets.tolist()) == set(stream[1:s.n_windows * L + 1].tolist())  # positions 1..n_windows*L
    for k in (0, 5, s.n_windows - 1):  # windows are contiguous slices of the virtual stream
        st = int(s.order[k]) * L
        np.testing.assert_array_equal(wins[k], stream[st:st + L + 1])
    assert not np.array_equal(s.order, np.arange(s.n_windows))


def test_pretrain_mask_restricts_pieces(pre_store):
    s = PretrainStream(pre_store, np.array([False, True, False, True, False]), seq_len=64)
    allowed = np.concatenate([pre_store.get(1), pre_store.get(3)]).astype(np.int64)
    assert set(np.concatenate([s.window(k) for k in range(s.n_windows)]).tolist()) <= set(allowed.tolist())


def test_same_seed_same_batches_and_resume(pre_store):
    mask = np.ones(5, dtype=bool)
    mk = lambda seed: PretrainStream(pre_store, mask, seq_len=64, seed=seed)
    a = step_batches(mk(3), 0, micro_bs=2, accum=4)
    full = [next(a) for _ in range(8)]
    b = step_batches(mk(3), 5, micro_bs=2, accum=4)
    for s in range(5, 8):
        got = next(b)
        assert len(got) == 4 and got[0].shape == (2, 65) and got[0].dtype == torch.int64
        for x, y in zip(got, full[s]):
            assert torch.equal(x, y)
    again = step_batches(mk(3), 0, micro_bs=2, accum=4)
    assert all(torch.equal(x, y) for x, y in zip(next(again), full[0]))


def test_different_seed_differs(pre_store):
    mask = np.ones(5, dtype=bool)
    x = next(step_batches(PretrainStream(pre_store, mask, seq_len=64, seed=1), 0, 2, 4))
    y = next(step_batches(PretrainStream(pre_store, mask, seq_len=64, seed=2), 0, 2, 4))
    assert not all(torch.equal(p, q) for p, q in zip(x, y))


@pytest.fixture
def jazz_store(tmp_path):
    return _note_store(tmp_path / "n", [1500, 2500, 3000, 1800])


def test_jazz_window_deterministic_and_ranges(jazz_store, tok):
    ds = JazzWindows(jazz_store, tok, seq_len=2048, seed=3)
    a, b = ds[11], ds[11]
    assert a[0].dtype == np.int64 and a[0].shape == (2049,) and a[1].dtype == bool and a[1].shape == (2048,)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert not np.array_equal(ds[12][0], a[0])
    # augmentation parameters: transposition in +-5, stretch in [0.9, 1.1]
    plain = JazzWindows(jazz_store, tok, seq_len=2048, seed=3, augment=False)
    shifts, ratios = set(), []
    for j in range(60):
        ids, _, info = ds.sample(j)
        pids, _, pinfo = plain.sample(j)
        assert info["k0"] == pinfo["k0"] and info["piece"] == pinfo["piece"]
        n, pn = tok.decode(ids)[0], tok.decode(pids)[0]
        m = min(len(n), len(pn), 150)
        if m < 20:
            continue
        # compare the first notes after dropping none: pitches differ by a constant within +-5
        d = n["pitch"][:m].astype(int) - pn["pitch"][:m].astype(int)
        if len(set(d.tolist())) == 1:
            shifts.add(int(d[0]))
            assert abs(d[0]) <= 5
            ratios.append(n["dur"][:m].sum() / pn["dur"][:m].sum())
    assert len(shifts) > 3 and all(-5 <= s <= 5 for s in shifts)
    assert len(ratios) > 10 and 0.88 <= min(ratios) and max(ratios) <= 1.12
    assert np.std(ratios) > 0.01  # the stretch really varies


def test_jazz_window_types(jazz_store, tok):
    n = 10000
    ds = JazzWindows(jazz_store, tok, seq_len=2048, seed=1)
    types = {"start": 0, "end": 0, "interior": 0}
    for j in range(n):
        ids, mask, info = ds.sample(j)
        types[info["type"]] += 1
        assert mask.any()
        if info["k0"] == 0:  # PLAN 5.4: BOS iff k = 0
            assert ids[0] == tok.bos
        else:
            assert ids[0] != tok.bos
        if info["type"] == "start":
            assert info["k0"] == 0 and ids[0] == tok.bos
        if info["type"] == "end":
            last = ids[ids != tok.pad][-1]
            assert last == tok.eos
    assert abs(types["start"] / n - 0.05) < 0.01 and abs(types["end"] / n - 0.05) < 0.01


def test_jazz_bos_eos_pad(tmp_path, tok):
    ds = JazzWindows(_note_store(tmp_path / "n", [30, 1]), tok, seq_len=2048)  # the 1-note piece is excluded
    assert len(ds.pieces) == 1
    for j in range(40):
        ids, mask, info = ds.sample(j)
        real = ids != tok.pad
        assert ids[0] == tok.bos and ids[real][-1] == tok.eos  # k = 0 and end reached, whatever the type
        assert real.sum() > 2 and not real[real.sum():].any() and real[:real.sum()].all()
        np.testing.assert_array_equal(mask, real[1:])  # False on PAD targets, never all-PAD
        assert mask.any() and not mask[real.sum() - 1:].any()
    ds0 = JazzWindows(_note_store(tmp_path / "n2", [30, 1]), tok, augment=False)
    assert ds0.sample(0)[0].shape == (2049,)


def test_jazz_piece_ids_and_split_guard(tmp_path, tok, monkeypatch):
    monkeypatch.setattr(guard, "RESULTS_DIR", tmp_path / "results")
    st = _note_store(tmp_path / "n", [900, 900, 900], ["train", "val", "train"])
    assert set(JazzWindows(st, tok).pieces.tolist()) == {0, 2}
    assert JazzWindows(st, tok, split="val", piece_ids=[1]).pieces.tolist() == [1]
    assert all(JazzWindows(st, tok, split="val", piece_ids=[1]).sample(j)[2]["piece"] == 1 for j in range(5))
    st2 = _note_store(tmp_path / "n2", [900], ["test"])
    with pytest.raises(PermissionError):
        JazzWindows(st2, tok, split="test")
    with pytest.raises(PermissionError):  # piece_ids must not bypass the guard
        JazzWindows(st2, tok, split="test", piece_ids=[0])
    with pytest.raises(ValueError):  # a val row is not in split "train"
        JazzWindows(st, tok, split="train", piece_ids=[0, 1])
    st3 = _note_store(tmp_path / "n3", [900, 900], ["train", "test"])
    with pytest.raises(ValueError):
        JazzWindows(st3, tok, split="train", piece_ids=[1])


def test_jazz_windows_pickle_by_path(jazz_store, tok):
    """M1: workers get the dataset by pickle; the note memmap is reopened from its path, not copied."""
    import pickle
    ds = JazzWindows(jazz_store, tok, seq_len=256, seed=5)
    blob = pickle.dumps(ds)
    ds2 = pickle.loads(blob)
    assert isinstance(ds2.store.notes, np.memmap) and ds2.store.dir == jazz_store.dir
    assert len(blob) < jazz_store.notes.nbytes
    for j in (0, 7):
        a, b = ds.sample(j), ds2.sample(j)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


def test_jazz_step_batches_resume(jazz_store, tok, monkeypatch):
    import jazzloop.data as data
    seen = []
    real = data.DataLoader

    def spy(*a, **kw):
        seen.append(kw.get("multiprocessing_context"))
        return real(*a, **kw)
    monkeypatch.setattr(data, "DataLoader", spy)
    ds = JazzWindows(jazz_store, tok, seq_len=256, seed=5)
    ref_it = jazz_step_batches(ds, 0, micro_bs=2, accum=2, workers=0)  # 4 windows per step
    ref = [next(ref_it) for _ in range(5)]
    for workers in (0, 2):
        it = jazz_step_batches(ds, 3, micro_bs=2, accum=2, workers=workers)
        assert seen[-1] == ("forkserver" if workers else None)  # never fork a multi-threaded trainer
        for s in (3, 4):
            got = next(it)
            assert len(got) == 2 and got[0][0].shape == (2, 257) and got[0][0].dtype == torch.int64
            assert got[0][1].dtype == torch.bool and got[0][1].shape == (2, 256)
            for (x, m), (y, n) in zip(got, ref[s]):
                assert torch.equal(x, y) and torch.equal(m, n)
        del it


@pytest.mark.parametrize("L", [10, 2049, 5000])
def test_eval_windows_score_each_token_once(L):
    ids = np.arange(L)
    wins = eval_windows(ids)
    scored = np.concatenate([w[s:] for w, s in wins])
    np.testing.assert_array_equal(np.sort(scored), np.arange(1, L))
    assert wins[0][1] == 1 and all(len(w) <= 2049 for w, _ in wins)
    assert all(len(w) - s <= 1024 for w, s in wins[1:])
    ids_t, start, mask = collate_eval(wins, pad=-1)
    assert ids_t.shape == (len(wins), 2049) and mask.shape == (len(wins), 2048)
    got = ids_t[:, 1:][mask]
    np.testing.assert_array_equal(np.sort(got.numpy()), np.arange(1, L))
    assert (ids_t[:, 1:][mask] != -1).all()  # every scored cell is a real token, never PAD
    for b, (w, _) in enumerate(wins):
        assert not mask[b, len(w) - 1:].any() and (ids_t[b, len(w):] == -1).all()  # padded tail is never scored
    assert eval_windows(np.arange(1)) == []


def test_fixed_subset(tmp_path):
    st = _token_store(tmp_path / "t", [100, 200, 300, 400, 500, 600], ["train", "val", "train", "train", "val", "train"])
    a = fixed_subset(st, "train", 700, seed=2)
    np.testing.assert_array_equal(a, fixed_subset(st, "train", 700, seed=2))
    assert set(a.tolist()) <= {0, 2, 3, 5} and st.lengths[a].sum() >= 700
    assert st.lengths[a[:-1]].sum() < 700  # minimal prefix
    assert len(fixed_subset(st, "train", 10 ** 9)) == 4
    assert steps_per_epoch(21_000_000) == 161
