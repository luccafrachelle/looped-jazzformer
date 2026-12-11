import sys, zipfile, statistics, collections
sys.path.insert(0, '/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts')
import midiparse
zpath = sys.argv[1]
z = zipfile.ZipFile(zpath)
files = [i for i in z.infolist() if not i.is_dir() and i.filename.endswith('.midi')]
divs = collections.Counter(); tempo_sets = collections.Counter(); ntr = collections.Counter(); fmts = collections.Counter()
progs = collections.Counter(); ped_files = 0; tot_cc64 = 0; tot_notes = 0; tot_dur = 0.0
nps_list = []; vel_all = collections.Counter(); errs = 0; othercc = collections.Counter(); ts = collections.Counter()
pitch_min = 128; pitch_max = -1; durs = []; ioi_small = 0; ioi_tot = 0
for i in files:
    data = z.read(i)
    try:
        notes, pedal, info = midiparse.notes_and_info(data)
    except Exception as ex:
        errs += 1; continue
    divs[info['div']] += 1; fmts[info['fmt']] += 1; ntr[info['ntrks']] += 1
    tempo_sets[tuple(sorted(set(t for _, t in info['tempos'])))] += 1
    for p in info['programs']: progs[p] += 1
    for k, v in info['other_cc'].items(): othercc[k] += v
    for t in info['timesigs']: ts[t[1:]] += 1
    if info['n_cc64'] > 0: ped_files += 1
    tot_cc64 += info['n_cc64']
    if not notes: continue
    dur = max(n[1] for n in notes)
    tot_notes += len(notes); tot_dur += dur; durs.append(dur)
    if dur > 0: nps_list.append(len(notes) / dur)
    for n in notes:
        vel_all[n[3]] += 1
        pitch_min = min(pitch_min, n[2]); pitch_max = max(pitch_max, n[2])
print(zpath)
print('files', len(files), 'parse errors', errs)
print('formats', fmts, 'ntracks', ntr)
print('ticks per beat (division)', divs)
print('tempo sets (top)', tempo_sets.most_common(5))
print('time signatures', ts.most_common(5))
print('programs (ch,prog)', progs.most_common(5))
print('files with CC64 sustain events', ped_files, 'total CC64 events', tot_cc64)
print('other CCs', othercc.most_common(5))
print('total notes', tot_notes, 'total hours (to last note-off)', round(tot_dur / 3600, 2))
print('overall notes/sec', round(tot_notes / tot_dur, 3), 'notes/hour', round(tot_notes / tot_dur * 3600))
q = statistics.quantiles(nps_list, n=20)
print('per-file notes/sec: mean', round(statistics.mean(nps_list), 2), 'median', round(statistics.median(nps_list), 2), 'p5', round(q[0], 2), 'p95', round(q[-1], 2), 'max', round(max(nps_list), 2))
print('per-file notes: median', statistics.median([0]))
print('per-file duration s: median', round(statistics.median(durs), 1), 'mean', round(statistics.mean(durs), 1))
vs = sorted(vel_all.items()); nv = sum(vel_all.values())
print('distinct velocity values', len(vel_all), 'min', vs[0][0], 'max', vs[-1][0], 'mean', round(sum(k * c for k, c in vs) / nv, 1))
print('pitch range', pitch_min, pitch_max)
