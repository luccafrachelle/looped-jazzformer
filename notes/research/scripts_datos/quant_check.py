import sys, os, collections, statistics
sys.path.insert(0, '/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts')
import midiparse
for p in sys.argv[1:]:
    data = open(p, 'rb').read()
    try:
        fmt, ntrks, div, tracks = midiparse.parse(data)
        notes, pedal, info = midiparse.notes_and_info(data)
    except Exception as ex:
        print(p, 'ERR', ex); continue
    # onset ticks modulo a 16th-note grid
    ticks = []
    for tr in tracks:
        for e in tr:
            if e[1] == 0x90 and e[4] and e[4] > 0: ticks.append(e[0])
    grid = div // 4 if div >= 4 else 1
    on_grid = sum(1 for t in ticks if t % grid == 0) / max(1, len(ticks))
    grid32 = max(1, div // 8)
    on32 = sum(1 for t in ticks if t % grid32 == 0) / max(1, len(ticks))
    vels = collections.Counter(n[3] for n in notes)
    dur = max(n[1] for n in notes) if notes else 0
    print(os.path.basename(p), 'fmt', fmt, 'ntrks', ntrks, 'tpq', div, 'tempos', info['tempos'][:3], 'n_tempo', info['n_tempos'], 'notes', len(notes), 'dur_s', round(dur, 1), 'nps', round(len(notes) / dur, 2) if dur else None,
          'frac_on_16th_grid', round(on_grid, 3), 'frac_on_32nd_grid', round(on32, 3), 'distinct_vel', len(vels), 'cc64', info['n_cc64'], 'programs', info['programs'][:4])
