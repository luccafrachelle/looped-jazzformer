"""Fingerprints with positions: skyline n-grams keyed by hash -> first start time; optional interval (transposition-invariant) mode."""
import sys
sys.path.insert(0, '/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts')
import fp

def grams(op, n=8, mode='abs', win=0.035, min_distinct=3):
    sk = fp.skyline(op, win)
    P = [p for _, p in sk]; T = [t for t, _ in sk]
    out = {}
    for i in range(len(P) - n + 1):
        g = P[i:i+n]
        if len(set(g)) < min_distinct: continue
        key = tuple(g) if mode == 'abs' else tuple(g[k+1] - g[k] for k in range(n - 1))
        h = hash(key)
        if h not in out: out[h] = T[i]
    return out
