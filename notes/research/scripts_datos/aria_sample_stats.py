import sys, os, json, statistics, collections
sys.path.insert(0, '/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts')
import midiparse
def iter_dir(d):
    idx = json.load(open(os.path.join(d, 'index.json')))
    for e in idx:
        if e['name'].endswith('.mid'):
            yield e['name'], open(os.path.join(d, e['safe']), 'rb').read()
def summarize(items, label):
    divs = collections.Counter(); tempo_sets = collections.Counter(); ntr = collections.Counter(); fmts = collections.Counter()
    progs = collections.Counter(); ped_files = 0; tot_cc64 = 0; tot_notes = 0; tot_dur = 0.0; nps = []; durs = []; errs = 0
    vel = collections.Counter(); othercc = collections.Counter(); ts = collections.Counter(); ped_vals = collections.Counter(); nnotes = []
    for name, data in items:
        try:
            notes, pedal, info = midiparse.notes_and_info(data)
        except Exception as ex:
            errs += 1; continue
        divs[info['div']] += 1; fmts[info['fmt']] += 1; ntr[info['ntrks']] += 1
        tempo_sets[tuple(sorted(set(t for _, t in info['tempos'])))] += 1
        for p in info['programs']: progs[p] += 1
        for k, v in info['other_cc'].items(): othercc[k] += v
        for t in info['timesigs']: ts[t[1:]] += 1
        if info['n_cc64']: ped_files += 1
        tot_cc64 += info['n_cc64']
        for _, _, v in pedal: ped_vals[v] += 1
        if not notes: continue
        dur = max(n[1] for n in notes)
        tot_notes += len(notes); tot_dur += dur; durs.append(dur); nnotes.append(len(notes))
        if dur > 0: nps.append(len(notes) / dur)
        for n in notes: vel[n[3]] += 1
    print('==', label)
    print('files', len(durs), 'parse errors', errs, 'formats', dict(fmts), 'ntracks', dict(ntr))
    print('ticks/beat', dict(divs), 'tempo sets', tempo_sets.most_common(3), 'timesigs', ts.most_common(3))
    print('programs', progs.most_common(3), 'other CCs', othercc.most_common(5))
    print('files with CC64', ped_files, 'CC64 events', tot_cc64, 'CC64 values', ped_vals.most_common(4))
    print('total notes', tot_notes, 'hours', round(tot_dur / 3600, 2), 'overall notes/s', round(tot_notes / tot_dur, 3), 'notes/hour', round(tot_notes / tot_dur * 3600))
    q = statistics.quantiles(nps, n=20)
    print('per-file nps mean', round(statistics.mean(nps), 2), 'median', round(statistics.median(nps), 2), 'p5', round(q[0], 2), 'p95', round(q[-1], 2))
    print('per-file duration s: mean', round(statistics.mean(durs), 1), 'median', round(statistics.median(durs), 1), 'p5', round(statistics.quantiles(durs, n=20)[0], 1), 'p95', round(statistics.quantiles(durs, n=20)[-1], 1))
    print('per-file notes: mean', round(statistics.mean(nnotes)), 'median', statistics.median(nnotes))
    vs = sorted(vel.items()); nv = sum(vel.values())
    print('velocity distinct', len(vel), 'min', vs[0][0], 'max', vs[-1][0], 'top values', vel.most_common(8))
if __name__ == '__main__':
    summarize(iter_dir(sys.argv[1]), sys.argv[1])
