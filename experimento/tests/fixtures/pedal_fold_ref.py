"""Reference pedal folding, copied verbatim from notes/research/scripts_tok/pedal_compare.py (l. 25-49).
Do not import that script: its CLI runs at module level."""
import numpy as np

def pedal_intervals(score_sec, t_end):
    ev = sorted((c.time, c.value >= 64) for tr in score_sec.tracks for c in tr.controls if c.number == 64)
    st, en, down = [], [], None
    for t, d in ev:
        if d and down is None: down = t
        elif not d and down is not None:
            if t > down: st.append(down); en.append(t)
            down = None
    if down is not None and t_end > down: st.append(down); en.append(t_end)
    return np.array(st), np.array(en)

def fold(on, off, pitch, st, en):
    """MT rule: an offset inside a pedal-down span moves to the pedal release, capped at the next onset of
    the same pitch (never shortened). Same logic as fold_pedal() in recommended_cfg.py, vectorized."""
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
