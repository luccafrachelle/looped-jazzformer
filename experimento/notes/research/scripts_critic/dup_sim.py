"""How the main fingerprint score (skyline 50 ms, 6-gram absolute pitches, offset vote 1 s +-1 bin, normalised by
min(n_q, n_ref), as in notes/research/scripts_datos/fp_calibrate2.py) reacts to perturbations of real Aria MIDI:
'same recording' variants (AMT noise, trim, speed) and a simulated 'other performance of the same score'.
Args: directory with Aria tar members (untrusted; parsed only)."""
import sys, os, collections
import numpy as np
from symusic import Score
def load(path):
    try:
        sc = Score.from_midi(open(path, "rb").read()).to("second")
    except Exception:
        return None
    n = [(x.time, x.pitch) for t in sc.tracks for x in t.notes]
    if len(n) < 300: return None
    n.sort(); a = np.array(n, float)
    return a if a[-1, 0] - a[0, 0] >= 60 else None
def grams(a, n=6, win=0.05):
    t, p = a[:, 0], a[:, 1].astype(int)
    sk_t, sk_p = [], []; i = 0
    while i < len(t):
        j = i + 1; top = p[i]
        while j < len(t) and t[j] - t[i] <= win:
            top = max(top, p[j]); j += 1
        sk_t.append(t[i]); sk_p.append(top); i = j
    out = {}
    for i in range(len(sk_p) - n + 1):
        g = tuple(sk_p[i:i + n])
        if len(set(g)) < 3: continue
        out.setdefault(hash(g), sk_t[i])
    return out
def score(q, r):
    bins = collections.Counter(round((r[h] - tq) / 1.0) for h, tq in q.items() if h in r)
    best = max((c + bins.get(b - 1, 0) + bins.get(b + 1, 0) for b, c in bins.items()), default=0)
    return best / max(1, min(len(q), len(r)))
def amt_noise(a, rng, jit, dele, ins):
    a = a[rng.random(len(a)) >= dele].copy()
    a[:, 0] += np.clip(rng.normal(0, jit, len(a)), -2.5 * jit, 2.5 * jit)
    k = int(ins * len(a))
    if k:
        src = a[rng.integers(0, len(a), k)].copy()
        src[:, 0] += rng.uniform(-0.2, 0.2, k); src[:, 1] = np.clip(src[:, 1] + rng.integers(-7, 8, k), 21, 108)
        a = np.vstack([a, src])
    return a[np.argsort(a[:, 0], kind="stable")]
def warp(a, rng, base, rubato):
    """time map with a global factor and a smooth random local tempo (log-tempo random walk, ~5 s correlation)."""
    t0, t1 = a[0, 0], a[-1, 0]; grid = np.arange(t0, t1 + 1.0, 0.5)
    lt = np.cumsum(rng.normal(0, rubato, len(grid))); lt -= np.convolve(lt, np.ones(10) / 10, mode="same") * 0.5
    rate = base * np.exp(lt - lt.mean())
    newt = np.concatenate([[0.0], np.cumsum(rate[:-1] * 0.5)])
    b = a.copy(); b[:, 0] = np.interp(a[:, 0], grid, newt); return b
VARIANTS = {
    "misma grabación, ruido de AMT leve (8 ms, -2 %, +1 %)": lambda a, g: amt_noise(a, g, 0.008, 0.02, 0.01),
    "misma grabación, ruido de AMT mayor (10 ms, -5 %, +3 %)": lambda a, g: amt_noise(a, g, 0.010, 0.05, 0.03),
    "misma grabación, recortada 15 % al inicio + ruido leve": lambda a, g: amt_noise(a[a[:, 0] >= a[0, 0] + 0.15 * (a[-1, 0] - a[0, 0])], g, 0.008, 0.02, 0.01),
    "misma grabación, velocidad x1,01 + ruido leve": lambda a, g: amt_noise(warp(a, g, 1.01, 0.0), g, 0.008, 0.02, 0.01),
    "misma grabación, velocidad x1,02 + ruido leve": lambda a, g: amt_noise(warp(a, g, 1.02, 0.0), g, 0.008, 0.02, 0.01),
    "misma grabación, velocidad x1,04 + ruido leve": lambda a, g: amt_noise(warp(a, g, 1.04, 0.0), g, 0.008, 0.02, 0.01),
    "otra interpretación (mismas notas), tempo x1,00 + rubato": lambda a, g: amt_noise(warp(a, g, 1.00, 0.01), g, 0.02, 0.05, 0.03),
    "otra interpretación (mismas notas), tempo x1,03 + rubato": lambda a, g: amt_noise(warp(a, g, 1.03, 0.01), g, 0.02, 0.05, 0.03),
}
d = sys.argv[1]
files = sorted(os.listdir(d))
rng = np.random.default_rng(0)
pieces = []
for f in files:
    a = load(os.path.join(d, f))
    if a is not None: pieces.append(a)
    if len(pieces) >= 300: break
dur = np.array([p[-1, 0] - p[0, 0] for p in pieces])
print(f"piezas: {len(pieces)}; duración mediana {np.median(dur):.0f} s (p10 {np.percentile(dur, 10):.0f}, p90 {np.percentile(dur, 90):.0f})")
for name, fn in VARIANTS.items():
    s = np.array([score(grams(fn(a, rng)), grams(a)) for a in pieces])
    print(f"{name:62s} mediana {np.median(s):.2f}  p10 {np.percentile(s, 10):.2f}  >=0,5: {np.mean(s >= 0.5):.0%}  [0,3;0,5): {np.mean((s >= 0.3) & (s < 0.5)):.0%}  [0,08;0,3): {np.mean((s >= 0.08) & (s < 0.3)):.0%}")
