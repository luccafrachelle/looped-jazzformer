"""Album-disjoint PiJAMA train/val/test splits (port of notes/research/scripts_datos/pijama_split.py)."""
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict

import pandas as pd

FP_THRESHOLD = 0.08
DUP_KEYS = ("youtube_url", "acoust_id", "mb_recording_id")


def normalize_title(s) -> str:
    """NFKD -> ascii, lowercase, drop (...) and [...] spans, keep alphanumerics, collapse spaces, drop a leading 'the '."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s[4:] if s.startswith("the ") else s


def has_title_in_train(split: pd.Series, title_norm: pd.Series) -> pd.Series:
    """True where the normalized title also occurs on a train piece (trivially True for train rows)."""
    return title_norm.isin(set(title_norm[split == "train"]))


def duplicate_edges(meta: pd.DataFrame, fp_pairs) -> list:
    """Row-position edges joining tracks that share a URL / AcoustID / MB recording, or fingerprint >= 0.08.

    ``fp_pairs``: (row_i, row_j, score) tuples; positions index ``meta`` by row order.
    """
    edges = [(int(i), int(j)) for i, j, v in fp_pairs if v >= FP_THRESHOLD]
    for key in DUP_KEYS:
        g = defaultdict(list)
        for pos, v in enumerate(meta[key].fillna("").astype(str)):
            if v:
                g[v].append(pos)
        for v in g.values():
            edges.extend((v[0], a) for a in v[1:])
    return edges


def album_groups(meta: pd.DataFrame, edges) -> pd.Series:
    """Union-find over ``artist|album`` keys, merged along ``edges``; returns per row the smallest member key of its group."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    keys = [f"{a}|{b}" for a, b in zip(meta["artist"], meta["album"])]
    for k in keys:
        find(k)
    for i, j in edges:
        parent[find(keys[i])] = find(keys[j])
    smallest = {}  # root -> lexicographically smallest member key (independent of edge order)
    for k in keys:
        r = find(k)
        smallest[r] = min(k, smallest.get(r, k))
    return pd.Series([smallest[find(k)] for k in keys], index=meta.index, name="group")


def album_disjoint_split(meta: pd.DataFrame, groups: pd.Series, frac: float = 0.10,
                         max_group_hours: float = 2.0) -> pd.Series:
    """Hash-ordered greedy assignment of whole groups to test, then val, then train.

    A group is held out only if it is <= max_group_hours and every pianist in it keeps >= 1 group in train.
    """
    pos = defaultdict(list)
    for i, g in enumerate(groups.to_numpy()):
        pos[g].append(i)
    artists = meta["artist"].to_numpy()
    albums = meta["album"].to_numpy()
    secs = meta["duration_sec"].astype(float).to_numpy()
    hours = lambda idx: sum(secs[i] for i in idx) / 3600  # seconds summed first, one division (as the reference)
    tot = hours(range(len(meta)))
    gl = sorted(pos.values(), key=lambda idx: hashlib.sha1(
        "|".join(sorted({f"{artists[i]}|{albums[i]}" for i in idx})).encode()).hexdigest())
    artist_groups = Counter()
    for idx in pos.values():
        for a in {artists[i] for i in idx}:
            artist_groups[a] += 1
    assign = [None] * len(meta)
    held, split_h = Counter(), Counter()
    for idx in gl:
        arts = {artists[i] for i in idx}
        h = hours(idx)
        ok = h <= max_group_hours and all(artist_groups[a] - held[a] >= 2 for a in arts)
        if ok and split_h["test"] + h <= frac * tot:
            target = "test"
        elif ok and split_h["val"] + h <= frac * tot:
            target = "val"
        else:
            target = "train"
        if target != "train":
            for a in arts:
                held[a] += 1
        split_h[target] += h
        for i in idx:
            assign[i] = target
    return pd.Series(assign, index=meta.index, name="split")
