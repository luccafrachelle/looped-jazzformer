"""Estimate how many Aria P-all files share a composition key with another file.
Arg: path to aria metadata.json (untrusted data; only parsed as JSON)."""
import sys, json, collections
d = json.load(open(sys.argv[1]))
files = {}
for fid, v in d.items():
    segs = [s for s in v.get('audio_scores', {}).values() if isinstance(s, (int, float))]
    if any(s >= 0.9 for s in segs):
        files[fid] = v.get('metadata', {})
n = len(files)
genre = collections.Counter(m.get('genre', '<none>') for m in files.values())
has_comp = sum(1 for m in files.values() if 'composer' in m)
def key(m):
    if 'composer' not in m: return None
    if 'opus' not in m and 'piece_number' not in m: return None
    return (m['composer'], m.get('opus'), m.get('piece_number'))
keys = collections.Counter(key(m) for m in files.values() if key(m) is not None)
keyed = sum(keys.values())
shared = sum(c for c in keys.values() if c >= 2)
print(f"P-all files (some segment >= 0.9): {n}")
print("genre:", {g: round(c / n, 3) for g, c in genre.most_common(6)})
print(f"with composer: {has_comp / n:.3f}; with composer+(opus|piece_number): {keyed / n:.3f}")
print(f"files whose (composer, opus, piece_number) is shared with >= 1 other file: {shared} = {shared / n:.3f} of P-all")
sizes = collections.Counter(min(c, 10) for c in keys.values())
print("group sizes (capped 10):", dict(sorted(sizes.items())))
# expected fraction of a 0.5% random held-out that has a same-key sibling in train
p_sib = sum(c * (1 - 0.005 ** (c - 1)) for c in keys.values() if c >= 2) / n
print(f"held-out files with a same-key sibling left in train (approx): {p_sib:.3f}")
