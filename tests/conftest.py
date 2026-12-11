import pytest


def pytest_collection_modifyitems(config, items):
    try:
        import torch
        has_gpu = torch.cuda.is_available()
    except Exception:
        has_gpu = False
    if has_gpu:
        return
    skip = pytest.mark.skip(reason="CUDA GPU not available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


def make_midi_bytes(notes, tpq=384, tempos=((0, 120.0),), cc64=None):
    """Build a synthetic MIDI file.

    notes: iterable of (start_tick, dur_ticks, pitch, vel) or (..., track_index).
    tempos: iterable of (tick, bpm). cc64: optional iterable of (tick, value), written on track 0.
    """
    import symusic

    sc = symusic.Score(tpq)
    for tick, bpm in tempos:
        sc.tempos.append(symusic.Tempo(time=int(tick), mspq=int(round(60e6 / bpm))))
    notes = [tuple(x) if len(x) == 5 else tuple(x) + (0,) for x in notes]
    ntracks = max([x[4] for x in notes] + [0]) + 1
    tracks = [symusic.Track(program=0) for _ in range(ntracks)]
    for st, du, p, v, ti in notes:
        tracks[ti].notes.append(symusic.Note(time=int(st), duration=int(du), pitch=int(p), velocity=int(v)))
    for tick, val in cc64 or []:
        tracks[0].controls.append(symusic.ControlChange(time=int(tick), number=64, value=int(val)))
    sc.tracks.extend(tracks)
    return sc.dumps_midi()


@pytest.fixture(scope="session")
def tok():
    from jazzloop.tokenizer import Tok, build_tokenizer

    return Tok(build_tokenizer())


@pytest.fixture(scope="session")
def tok_path(tmp_path_factory):
    """The TSD-10ms tokenizer saved to a file (scripts refuse a missing --tokenizer)."""
    from jazzloop.tokenizer import build_tokenizer

    p = tmp_path_factory.mktemp("tokenizer") / "tsd10ms.json"
    build_tokenizer().save(p)
    return p
