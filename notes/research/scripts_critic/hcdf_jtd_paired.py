"""HCDF downbeat-ratio check on JTD (Task 14 spec: 50 ms frames, velocity-weighted chroma while sounding,
Gaussian sigma 200 ms, L1, Harte tonal centroid r=(1,1,0.5), HCDF(n)=||z(n+1)-z(n-1)||, peaks = local maxima
above the piece's 80th percentile, ratio = peak rate within +-150 ms of a downbeat / rate outside).
Variants: real pitches; each note's pitch class drawn at random (keeps rhythm, destroys harmony);
smoothed onset density (no pitch at all). Args: path to the JTD zip (untrusted; parsed only)."""
import sys, zipfile, csv, io
import numpy as np
from symusic import Score
FR = 0.05

def fold(on, off, pitch, st, en):  # copied from notes/research/scripts_tok/pedal_compare.py (via critic/scripts/ts_jitter.py)
    f = off.copy()
    if len(st):
        i = np.searchsorted(st, off, side="right") - 1
        m = (i >= 0) & (off < en[np.maximum(i, 0)])
        f[m] = en[i[m]]
    order = np.lexsort((on, pitch)); nxt = np.full(len(on), np.inf)
    same = pitch[order][1:] == pitch[order][:-1]
    nxt[order[:-1]] = np.where(same, on[order][1:], np.inf)
    cap = (f > nxt) & (nxt > on)
    f[cap] = np.maximum(nxt[cap], off[cap])
    return f
PHI = np.array([[np.sin(l * 7 * np.pi / 6) for l in range(12)], [np.cos(l * 7 * np.pi / 6) for l in range(12)],
                [np.sin(l * 3 * np.pi / 2) for l in range(12)], [np.cos(l * 3 * np.pi / 2) for l in range(12)],
                [0.5 * np.sin(l * 2 * np.pi / 3) for l in range(12)], [0.5 * np.cos(l * 2 * np.pi / 3) for l in range(12)]])
K = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2); K /= K.sum()   # sigma = 200 ms = 4 frames
def smooth(x):
    return np.apply_along_axis(lambda c: np.convolve(c, K, mode="same"), 0, x)
def hcdf_from(on, off, pc, vel, T):
    ch = np.zeros((T, 12))
    for a, b, p, v in zip(on, off, pc, vel):
        ch[int(a / FR):max(int(a / FR) + 1, int(b / FR)), p] += v
    ch = smooth(ch); s = ch.sum(1, keepdims=True)
    z = np.where(s > 0, (ch / np.where(s > 0, s, 1)) @ PHI.T, 0.0)
    h = np.zeros(T); h[1:-1] = np.linalg.norm(z[2:] - z[:-2], axis=1)
    return h
def peaks(h):
    thr = np.percentile(h, 80)
    return np.where((h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:]) & (h[1:-1] > thr))[0] + 1
def counts(h, near):
    pk = np.zeros(len(h), bool); pk[peaks(h)] = True
    return pk[near].sum(), near.sum(), pk[~near].sum(), (~near).sum()
z = zipfile.ZipFile(sys.argv[1])
dirs = sorted({n.rsplit("/", 1)[0] for n in z.namelist() if n.endswith("beats.csv")})
rng = np.random.default_rng(0)
tot = {k: np.zeros(4) for k in ("real", "random_pc", "onset_density")}
per_piece = {k: [] for k in tot}
n_used = 0
pairs = []
n_ped_files = [0]
for d in dirs:
    try:
        sc = Score.from_midi(z.read(d + "/piano_midi.mid")).to("second")
        notes = [(n.time, n.time + n.duration, n.pitch, n.velocity) for t in sc.tracks for n in t.notes]
        rows = list(csv.DictReader(io.StringIO(z.read(d + "/beats.csv").decode())))
    except Exception:
        continue
    db = np.array([float(r["beats"]) for r in rows if r.get("metre_auto") and float(r["metre_auto"]) == 1.0])
    if len(notes) < 50 or len(db) < 4: continue
    on, off, p, v = (np.array(x, float) for x in zip(*notes))
    ped = sorted((c.time, c.value) for t_ in sc.tracks for c in t_.controls if c.number == 64)
    st, en, down = [], [], None
    for tm, val in ped:
        if val >= 64 and down is None: down = tm
        elif val < 64 and down is not None: st.append(down); en.append(tm); down = None
    if down is not None: st.append(down); en.append(max(off.max(), down))
    n_ped_files[0] += bool(st)
    off = fold(on, off, p, np.array(st), np.array(en))
    T = int(off.max() / FR) + 2
    t = np.arange(T) * FR
    beats = np.array([float(r["beats"]) for r in rows])
    span = (t >= beats.min()) & (t <= beats.max())
    near = np.zeros(T, bool)
    for b in db: near[max(0, int((b - 0.15) / FR)):int((b + 0.15) / FR) + 1] = True
    hs = {"real": hcdf_from(on, off, p.astype(int) % 12, v, T),
          "random_pc": hcdf_from(on, off, rng.integers(0, 12, len(p)), v, T)}
    od = np.zeros(T); np.add.at(od, (on / FR).astype(int), 1.0); hs["onset_density"] = smooth(od[:, None])[:, 0]
    row = []
    for k in ("real", "random_pc"):
        row.append(counts(hs[k][span], near[span]))
    pairs.append((d.split("/")[-1].split("-")[0], row))
    n_used += 1

import collections
c = np.array([[r[0], r[1]] for _, r in pairs], float)  # [piece, variant, 4]
pian = np.array([p for p, _ in pairs])
def pooled(ix):
    s = c[ix].sum(0)
    return [(s[v, 0] / s[v, 1]) / (s[v, 2] / s[v, 3]) for v in (0, 1)]
full = pooled(np.arange(len(c)))
print("pieces", len(c), "pianists", len(set(pian)), "pooled real", round(full[0], 3), "random_pc", round(full[1], 3), "diff", round(full[0] - full[1], 3))
rng2 = np.random.default_rng(1)
groups = collections.defaultdict(list)
for i, p in enumerate(pian): groups[p].append(i)
keys = list(groups)
diffs = []
for _ in range(2000):
    pick = rng2.choice(len(keys), len(keys))
    ix = np.concatenate([groups[keys[j]] for j in pick])
    a, b = pooled(ix); diffs.append(a - b)
print("bootstrap by pianist: diff 95% CI", np.round(np.percentile(diffs, [2.5, 97.5]), 3))
