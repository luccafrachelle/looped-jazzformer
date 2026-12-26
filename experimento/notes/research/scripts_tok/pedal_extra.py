# Extra checks for the pedal clarification: (1) how many large fold extensions (>0.5 s) come from very long
# (>10 s) or unclosed final pedal presses; (2) whether a corpus' durations sit on a 32 ms frame grid.
# Usage: python -I pedal_extra.py press DIR_OR_ZIP [DIR_OR_ZIP ...]  |  python -I pedal_extra.py grid ZIP_OR_DIR [N_FILES]
import sys, os, collections, numpy as np
from symusic import Score
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pedal_compare.py")).read()
ns = {}; exec(compile(src.split("args = sys.argv[1:]")[0], "pedal_compare_helpers", "exec"), ns)  # reuse helpers only
mode, paths = sys.argv[1], sys.argv[2:]
if mode == "press":
    for path in paths:
        n_tot = big = big_long = big_unclosed = files_unclosed = 0; press_long_time = press_time = 0.0
        for name, data in ns["sources"](path):
            sc = Score.from_midi(data).to("second")
            nn = [n for tr in sc.tracks if not tr.is_drum for n in tr.notes]
            if not nn: continue
            on = np.array([n.time for n in nn]); off = np.array([n.time + n.duration for n in nn]); pitch = np.array([n.pitch for n in nn])
            t_end = float(off.max()); st, en = ns["pedal_intervals"](sc, t_end)
            if not len(st): continue
            ev = sorted((c.time, c.value >= 64) for tr in sc.tracks for c in tr.controls if c.number == 64)
            unclosed = bool(ev) and ev[-1][1]; files_unclosed += unclosed
            ext = ns["fold"](on, off, pitch, st, en) - off
            i = np.searchsorted(st, off, side="right") - 1; ok = i >= 0
            plen = np.where(ok, (en - st)[np.maximum(i, 0)], 0); last = ok & (i == len(st) - 1) & unclosed
            b = ext > 0.5; n_tot += len(nn); big += b.sum(); big_long += (b & (plen > 10)).sum(); big_unclosed += (b & last).sum()
            press_time += (en - st).sum(); press_long_time += (en - st)[(en - st) > 10].sum()
        print(f"{path}: notes extended >0.5 s by folding: {big/n_tot:.2%}; of those inside a press >10 s: {big_long/max(big,1):.0%}, "
              f"inside an unclosed final press: {big_unclosed/max(big,1):.0%}; files ending with pedal down: {files_unclosed}; "
              f"share of pedal-down time in presses >10 s: {press_long_time/press_time:.1%}")
else:
    nfiles = int(paths[1]) if len(paths) > 1 else 100
    d = np.concatenate([[n.duration for tr in Score.from_midi(data).to("second").tracks for n in tr.notes]
                        for _, data in list(ns["sources"](paths[0]))[:nfiles]])
    ms = d * 1000; r = np.mod(ms, 32.0)
    print(f"{paths[0]} ({nfiles} files): durations within 1 ms of a multiple of 32 ms: {np.mean(np.minimum(r, 32 - r) <= 1.0):.1%}; "
          f"chance ~6.3%; most frequent durations (ms): {[k for k, _ in collections.Counter(np.round(ms).astype(int)).most_common(8)]}")
