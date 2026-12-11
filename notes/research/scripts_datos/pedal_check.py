import sys, os, json, zipfile, bisect, statistics
sys.path.insert(0, '/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts')
import midiparse
def analyse(items, label):
    tot = 0; at_off = 0; under_ped = 0; ends_in_ped = 0; durs_ped = []; durs_noped = []
    for data in items:
        notes, pedal, info = midiparse.notes_and_info(data)
        if not pedal: continue
        offs = sorted(t for t, ch, v in pedal if v < 64)
        ons = sorted(t for t, ch, v in pedal if v >= 64)
        # pedal-down intervals
        ivs = []
        evs = sorted((t, v >= 64) for t, ch, v in pedal)
        down = None
        for t, d in evs:
            if d and down is None: down = t
            elif not d and down is not None: ivs.append((down, t)); down = None
        starts = [a for a, b in ivs]
        for on, off, p, vel, ch in notes:
            tot += 1
            k = bisect.bisect_left(offs, off - 0.012)
            if k < len(offs) and abs(offs[k] - off) <= 0.012: at_off += 1
            j = bisect.bisect_right(starts, on) - 1
            if j >= 0 and ivs[j][0] <= on < ivs[j][1]:
                under_ped += 1; durs_ped.append(off - on)
            else:
                durs_noped.append(off - on)
    print(label, 'notes', tot, f'offset within 12ms of a pedal-up: {100*at_off/tot:.1f}%', f'onset while pedal down: {100*under_ped/tot:.1f}%',
          'median dur (pedal down) %.3f s, (pedal up) %.3f s' % (statistics.median(durs_ped), statistics.median(durs_noped)))
d = sys.argv[1]
idx = json.load(open(os.path.join(d, 'index.json')))
analyse([open(os.path.join(d, e['safe']), 'rb').read() for e in idx[:300]], 'Aria random(300)')
z = zipfile.ZipFile(sys.argv[2])
names = [n for n in z.namelist() if n.endswith('.midi')][:300]
analyse([z.read(n) for n in names], 'PiJAMA Kong(300)')
