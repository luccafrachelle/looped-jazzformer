import glob, sys, random, collections, numpy as np
from symusic import Score, Track, Note
from miditok import TSD, TokenizerConfig

cfg = TokenizerConfig(
    pitch_range=(21, 109), beat_res={(0, 4): 50, (4, 12): 10}, num_velocities=32,
    special_tokens=["PAD", "BOS", "EOS"], use_velocities=True, use_time_signatures=False,
    use_tempos=False, use_sustain_pedals=False, use_chords=False, use_rests=False,
    use_programs=False, use_pitchdrum_tokens=False, remove_duplicated_notes=True)
tok = TSD(cfg)
print("vocab", len(tok), dict(collections.Counter(t.split("_")[0] for t in tok.vocab)))

def fold_pedal(score_sec):
    """Music-Transformer-style: extend note offsets while sustain is down (until pedal release
    or next onset of same pitch, whichever first); returns new ScoreSecond with one track, no pedals."""
    tr = score_sec.tracks[0]
    peds = sorted((p.time, p.time + p.duration) for p in tr.pedals)
    st = np.array([a for a, b in peds]); en = np.array([b for a, b in peds])
    notes = sorted(tr.notes, key=lambda n: (n.time, n.pitch))
    next_on = {}
    out = []
    for n in reversed(notes):
        off = n.time + n.duration
        if len(st):
            i = np.searchsorted(st, off, side="right") - 1
            if i >= 0 and off < en[i]:
                off = en[i]
        nxt = next_on.get(n.pitch)
        if nxt is not None and off > nxt:
            off = max(nxt, n.time + n.duration) if nxt > n.time else n.time + n.duration
        next_on[n.pitch] = n.time
        out.append(Note(n.time, max(off - n.time, 0.01), n.pitch, n.velocity, "second"))
    t2 = Track(name="piano", program=0, is_drum=False, ttype="second")
    for n in reversed(out): t2.notes.append(n)
    s2 = score_sec.copy(); s2.tracks = [t2] if hasattr(s2.tracks, '__len__') else s2.tracks
    return s2

paths = sorted(glob.glob(sys.argv[1] + "/**/*.midi", recursive=True)); random.seed(0); sample = random.sample(paths, 150)
nt = nn = 0; secs = 0.0; type_counts = collections.Counter(); durs_before = []; durs_after = []
for p in sample:
    s = Score(p).to("second")
    s2 = fold_pedal(s)
    durs_before += [n.duration for n in s.tracks[0].notes][:200]; durs_after += [n.duration for n in s2.tracks[0].notes][:200]
    st = s2.to("tick")
    seq = tok.encode(st)[0]
    nt += len(seq.ids); nn += len(s.tracks[0].notes); secs += s.end()
    type_counts.update(t.split("_")[0] for t in seq.tokens)
print(f"tok/note={nt/nn:.2f} tok/s={nt/secs:.1f} tok/hour={nt/secs*3600/1e3:.1f}k")
print("token type shares:", {k: round(v / nt, 3) for k, v in type_counts.items()})
print("median duration before/after folding (s): %.3f / %.3f" % (np.median(durs_before), np.median(durs_after)))
