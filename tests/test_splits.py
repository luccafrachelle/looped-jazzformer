from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jazzloop.splits import (album_disjoint_split, album_groups, duplicate_edges,
                             has_title_in_train, normalize_title)


def _meta(rows):
    return pd.DataFrame(rows, columns=["artist", "album", "title", "duration_sec", "youtube_url",
                                       "acoust_id", "mb_recording_id"])


def test_union_find_groups():
    meta = _meta([
        ("A", "a1", "t", 600, "u1", "", ""),
        ("A", "a1", "t", 600, "", "", ""),
        ("B", "b1", "t", 600, "u1", "", ""),  # shares a URL with A|a1
        ("C", "c1", "t", 600, "", "", ""),
        ("D", "d1", "t", 600, "", "", ""),
    ])
    edges = duplicate_edges(meta, [(3, 4, 0.5), (0, 3, 0.05)])  # 0.05 < 0.08: ignored
    assert (0, 2) in edges and (3, 4) in edges and len(edges) == 2
    g = album_groups(meta, edges)
    assert g[0] == g[1] == g[2]
    assert g[3] == g[4]
    assert g[0] != g[3]
    assert g[0] == "A|a1" and g[3] == "C|c1"  # smallest member key, not the union-find root
    # edge order must not change the labels
    g2 = album_groups(meta, edges[::-1])
    assert g2.tolist() == g.tolist()


def _synthetic():
    rows = []
    for p in range(10):
        for k in range(3):
            for t in range(4):
                rows.append((f"P{p}", f"alb{p}_{k}", f"t{t}", 300.0, "", "", ""))
    return _meta(rows)


def test_split_invariants():
    meta = _synthetic()
    g = album_groups(meta, [])
    s = album_disjoint_split(meta, g, frac=0.2)
    assert set(s) <= {"train", "val", "test"} and (s == "test").any()
    assert (s.groupby(g).nunique() == 1).all()
    for _, sub in s.groupby(meta["artist"]):
        assert (sub == "train").any()
    pd.testing.assert_series_equal(s, album_disjoint_split(meta, album_groups(meta, []), frac=0.2))


def test_split_skips_long_groups():
    meta = pd.concat([_synthetic(), _meta([("P0", "huge", "t", 3 * 3600, "", "", "")])], ignore_index=True)
    s = album_disjoint_split(meta, album_groups(meta, []), frac=0.9)
    assert s.iloc[-1] == "train"


def test_normalize_title():
    assert normalize_title("Body And Soul (Live)") == normalize_title("body and soul") == "body and soul"
    assert normalize_title("The Man I Love") == "man i love"
    assert normalize_title("Café [Take 2] - Blues!") == "cafe blues"


def test_has_title_in_train():
    split = pd.Series(["train", "train", "test", "test", "val"])
    title_norm = pd.Series(["a b", "c", "a b", "z", "c"])
    assert has_title_in_train(split, title_norm).tolist() == [True, True, True, False, True]


@pytest.mark.data
def test_canonical_reproduced():
    canon = pd.read_csv("notes/research/artefactos/pijama_album_disjoint_split.csv", dtype=str)
    out = pd.read_csv("data/splits/pijama_split.csv", dtype=str)
    m = canon.merge(out, left_on="id", right_on="piece_id", how="outer", indicator=True)
    assert (m["_merge"] == "both").all(), "id sets differ"
    bad = m.loc[m["album_disjoint_split"] != m["split_recomputed"], "id"].tolist()
    assert not bad, f"recomputed split differs from canonical for ids: {bad}"
