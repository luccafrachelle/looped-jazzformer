import sys, zipfile, json, collections, statistics
sys.path.insert(0, '/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts')
import midiparse
z = zipfile.ZipFile(sys.argv[1])
names = z.namelist()
metas = [n for n in names if n.endswith('metadata.json')]
m0 = json.loads(z.read(metas[0]))
print('metadata.json example keys:', list(m0.keys()))
print(json.dumps(m0)[:1500])
pian = collections.Counter(); dur = 0.0; tot_notes = 0; tot_mdur = 0.0; divs = collections.Counter(); ped = 0; tempos = collections.Counter(); nps = []
excerpt = []
for mpath in metas:
    m = json.loads(z.read(mpath))
    pian[m.get('pianist') or m.get('bandleader') or '?'] += 1
    d = mpath.rsplit('/', 1)[0]
    data = z.read(d + '/piano_midi.mid')
    notes, pedal, info = midiparse.notes_and_info(data)
    divs[info['div']] += 1; tempos[tuple(sorted(set(t for _, t in info['tempos'])))] += 1
    if info['n_cc64']: ped += 1
    if notes:
        md = max(n[1] for n in notes) - min(n[0] for n in notes)
        tot_notes += len(notes); tot_mdur += md
        if md > 0: nps.append(len(notes) / md)
    for k in ('excerpt_duration', 'duration'):
        if k in m:
            v = m[k]
            if isinstance(v, str) and ':' in v:
                p = [float(x) for x in v.split(':')]; v = p[-1] + 60 * p[-2] + (3600 * p[-3] if len(p) > 2 else 0)
            try: excerpt.append(float(v)); break
            except: pass
print('tracks', len(metas), 'unique pianists', len(pian))
print('top pianists', pian.most_common(25))
print('ticks/beat', divs, 'tempo sets', tempos.most_common(3), 'files with CC64', ped)
print('total notes', tot_notes, 'hours (MIDI span)', round(tot_mdur / 3600, 2), 'notes/s', round(tot_notes / tot_mdur, 2), 'median per-file nps', round(statistics.median(nps), 2))
if excerpt: print('excerpt duration sum h', round(sum(excerpt) / 3600, 2), 'n', len(excerpt))
