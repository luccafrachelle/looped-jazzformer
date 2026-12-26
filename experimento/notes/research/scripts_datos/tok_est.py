import sys, os, json, zipfile, math
sys.path.insert(0, '/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts')
import midiparse
def counts(notes, pedal):
    if not notes: return None
    dur = max(n[1] for n in notes)
    n = len(notes)
    abs_like = 3 * n + math.ceil(dur / 5.0)                     # (pitch,vel) + onset + duration per note, + <T> every 5 s
    q = lambda t: int(round(t * 100))                           # 10 ms grid
    onsets = sorted(set(q(x[0]) for x in notes))
    ts = 0; prev = 0
    for o in onsets:
        gap = o - prev
        if gap > 0: ts += math.ceil(gap / 100)                 # time-shift tokens of up to 1 s
        prev = o
    tsd_like = 3 * n + ts                                       # pitch, velocity, duration per note + time-shifts
    ev = sorted([q(x[0]) for x in notes] + [q(x[1]) for x in notes])
    ts2 = 0; prev = 0
    for t in sorted(set(ev)):
        gap = t - prev
        if gap > 0: ts2 += math.ceil(gap / 100)
        prev = t
    midi_like = 2 * n + ts2 + n                                 # note-on, note-off, time-shifts, + velocity token per note (upper bound)
    ped = len(pedal)
    return n, dur, abs_like, tsd_like, midi_like, ped
def run(items, label):
    T = [0] * 6
    for data in items:
        c = counts(*midiparse.notes_and_info(data)[:2])
        if c:
            for i, v in enumerate(c): T[i] += v
    n, dur = T[0], T[1]
    print(f'{label}: notes {n}, hours {dur/3600:.1f}, notes/s {n/dur:.2f} | tokens/note: abs-like {T[2]/n:.2f}, TSD-like {T[3]/n:.2f}, MIDI-like {T[4]/n:.2f} | pedal events/note {T[5]/n:.3f}')
mode = sys.argv[1]
if mode == 'dir':
    d = sys.argv[2]; idx = json.load(open(os.path.join(d, 'index.json')))
    run([open(os.path.join(d, e['safe']), 'rb').read() for e in idx if e['name'].endswith('.mid')], d.rsplit('/', 1)[-1])
else:
    z = zipfile.ZipFile(sys.argv[2])
    run([z.read(nm) for nm in z.namelist() if nm.endswith('.midi')], sys.argv[2].rsplit('/', 1)[-1])
