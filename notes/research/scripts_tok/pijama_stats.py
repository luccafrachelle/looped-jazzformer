import sys, glob, collections
import numpy as np
from symusic import Score

paths = sorted(glob.glob(sys.argv[1] + "/**/*.midi", recursive=True))
tot_notes = 0; tot_sec = 0.0
dens = []; tpqs = collections.Counter(); tempos = collections.Counter(); n_tempo_ev = []
ped = 0; cc64 = 0; ntracks = collections.Counter(); grid10 = []; vel_unique = []
ioi_all = []; dur_all = []; chord_frac = []
for i, p in enumerate(paths):
    try:
        s = Score(p)
    except Exception as e:
        print("ERR", p, e); continue
    tpqs[s.ticks_per_quarter] += 1
    n_tempo_ev.append(len(s.tempos))
    for t in s.tempos[:1]:
        tempos[round(t.qpm, 2)] += 1
    ntracks[len(s.tracks)] += 1
    ss = s.to("second")
    notes = [n for tr in ss.tracks for n in tr.notes]
    if not notes: continue
    on = np.array(sorted(n.time for n in notes))
    du = np.array([n.duration for n in notes])
    dur = ss.end()
    tot_notes += len(notes); tot_sec += dur
    dens.append(len(notes) / dur)
    ped += sum(len(tr.pedals) for tr in s.tracks)
    cc64 += sum(1 for tr in s.tracks for c in tr.controls if c.number == 64)
    grid10.append(np.mean(np.abs(on * 100 - np.round(on * 100)) < 1e-3))
    vel_unique.append(len(set(n.velocity for n in notes)))
    if i % 10 == 0:
        d = np.diff(on); ioi_all.append(d); dur_all.append(du)
        chord_frac.append(np.mean(d < 0.03))
dens = np.array(dens)
print(f"files={len(paths)} hours={tot_sec/3600:.1f} notes={tot_notes} notes/s overall={tot_notes/tot_sec:.2f}")
print("per-file notes/s percentiles 10/25/50/75/90/99:", np.percentile(dens, [10,25,50,75,90,99]).round(2))
print("tpq:", tpqs.most_common(5)); print("first tempo qpm:", tempos.most_common(5)); print("tempo events per file:", collections.Counter(n_tempo_ev).most_common(5))
print("tracks per file:", ntracks.most_common(5)); print("pedal objects:", ped, "cc64 msgs:", cc64)
print("frac onsets on 10ms grid (median over files):", np.median(grid10).round(3))
print("unique velocities per file (median):", np.median(vel_unique))
ioi = np.concatenate(ioi_all); du = np.concatenate(dur_all)
print("IOI ms percentiles 10/25/50/75/90:", (np.percentile(ioi, [10,25,50,75,90])*1000).round(1), " frac IOI<30ms:", np.mean(ioi<0.03).round(3))
print("dur ms percentiles 10/50/90/99:", (np.percentile(du, [10,50,90,99])*1000).round(0), "frac dur>5s:", np.mean(du>5).round(4), "frac dur>6s:", np.mean(du>6).round(4))
