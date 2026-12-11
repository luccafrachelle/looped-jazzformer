# Oore et al. / Music Transformer performance encoding token counter:
# NOTE_ON(128) NOTE_OFF(128) TIME_SHIFT(100 x 10ms, max 1 s) VELOCITY(32 bins, emitted only on change)
import glob, sys, random, numpy as np
from symusic import Score
paths = sorted(glob.glob(sys.argv[1] + "/**/*.midi", recursive=True)); random.seed(0); sample = random.sample(paths, 150)
tot_tok = tot_notes = 0; tot_sec = 0.0
for p in sample:
    s = Score(p).to("second"); tr = s.tracks[0]
    peds = sorted((x.time, x.time + x.duration) for x in tr.pedals)
    st = np.array([a for a, b in peds]); en = np.array([b for a, b in peds])
    evs = []
    for n in tr.notes:
        off = n.time + n.duration
        if len(st):
            i = np.searchsorted(st, off, side="right") - 1
            if i >= 0 and off < en[i]: off = en[i]
        on_q = int(round(n.time * 100)); off_q = max(int(round(off * 100)), on_q + 1)
        vb = min(n.velocity * 32 // 128, 31)
        evs.append((on_q, 1, n.pitch, vb)); evs.append((off_q, 0, n.pitch, None))
    evs.sort(key=lambda e: (e[0], e[1]))
    t = 0; v = None; ntok = 0
    for (tq, kind, pitch, vb) in evs:
        gap = tq - t
        if gap > 0: ntok += -(-gap // 100); t = tq
        if kind == 1:
            if vb != v: ntok += 1; v = vb
        ntok += 1
    tot_tok += ntok; tot_notes += len(tr.notes); tot_sec += s.end()
tpn = tot_tok / tot_notes
print(f"MT/Oore encoding on PiJAMA sample: tok/note={tpn:.2f} tok/s={tot_tok/tot_sec:.1f}")
for nlp in (1.953, 1.884):
    print(f"  PiJAMA paper NLP {nlp} nats/token -> {nlp*tpn/np.log(2):.2f} bits/note, {nlp*tot_tok/tot_sec/np.log(2):.1f} bits/s (approximate, assumes same encoding)")
