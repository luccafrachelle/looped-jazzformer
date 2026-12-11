"""(1) beats.csv header survey; (2) MIDI vs beats.csv 'piano' onset alignment; (3) two more readings of the spec:
'peak' = any frame above P80 (not only local maxima), and an anticipation window [-300, +150] ms. Pedal folded.
Args: JTD zip path (untrusted; parsed only)."""
import sys, zipfile, csv, io, collections
import numpy as np
from symusic import Score
src = open(sys.argv[2]).read()           # reuse fold/hcdf_from/kern definitions from hcdf_jtd_variants.py (my own script)
exec(src[:src.index("z = zipfile.ZipFile")])
z = zipfile.ZipFile(sys.argv[1])
dirs = sorted({n.rsplit("/", 1)[0] for n in z.namelist() if n.endswith("beats.csv")})
hdr = collections.Counter(); align = []; tot = collections.defaultdict(lambda: np.zeros(4)); n = 0
for d in dirs:
    rows = list(csv.DictReader(io.StringIO(z.read(d + "/beats.csv").decode())))
    hdr[tuple(rows[0].keys()) if rows else ()] += 1
    sc = Score.from_midi(z.read(d + "/piano_midi.mid")).to("second")
    notes = [(x.time, x.time + x.duration, x.pitch, x.velocity) for t in sc.tracks for x in t.notes]
    if len(notes) < 50 or len(rows) < 8: continue
    on, off, p, v = (np.array(x, float) for x in zip(*notes))
    pon = np.array([float(r["piano"]) for r in rows if r.get("piano")])
    if len(pon): 
        so = np.sort(on); i = np.clip(np.searchsorted(so, pon), 1, len(so) - 1)
        align.extend(np.minimum(np.abs(so[i] - pon), np.abs(so[i - 1] - pon)))
    ped = sorted((c.time, c.value) for t_ in sc.tracks for c in t_.controls if c.number == 64)
    st, en, down = [], [], None
    for tm, val in ped:
        if val >= 64 and down is None: down = tm
        elif val < 64 and down is not None: st.append(down); en.append(tm); down = None
    if down is not None: st.append(down); en.append(max(off.max(), down))
    off = fold(on, off, p, np.array(st), np.array(en))
    T = int(off.max() / FR) + 2; t = np.arange(T) * FR
    beats = np.array([float(r["beats"]) for r in rows]); span = (t >= beats.min()) & (t <= beats.max())
    db = np.array([float(r["beats"]) for r in rows if r.get("metre_auto") and float(r["metre_auto"]) == 1.0])
    if len(db) < 4: continue
    n += 1
    h = hcdf_from(on, off, p.astype(int) % 12, v, T)
    for wname, (lo, hi) in (("sym150", (0.15, 0.15)), ("antic-300+150", (0.30, 0.15))):
        near = np.zeros(T, bool)
        for b in db: near[max(0, int((b - lo) / FR)):int((b + hi) / FR) + 1] = True
        thr = np.percentile(h, 80)
        lm = np.zeros(T, bool); lm[1:-1] = (h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:]) & (h[1:-1] > thr)
        for pname, pk in (("local_max>P80", lm), ("frames>P80", h > thr)):
            a, b_ = pk[span & near], pk[span & ~near]
            tot[(wname, pname)] += [a.sum(), a.size, b_.sum(), b_.size]
print("beats.csv headers:", hdr.most_common(5))
al = np.array(align); print(f"MIDI vs beats.csv piano onsets: n={len(al)} median |dt|={np.median(al)*1000:.1f} ms, share <=30 ms {np.mean(al<=0.03):.2f}")
print("pieces", n)
for k, c in sorted(tot.items()): print(k, f"ratio {(c[0]/c[1])/(c[2]/c[3]):.3f}")
