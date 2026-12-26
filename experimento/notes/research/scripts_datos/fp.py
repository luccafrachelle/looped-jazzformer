"""Transcription-robust MIDI fingerprints: skyline pitch n-grams (+ optional coarse IOI)."""
import sys
sys.path.insert(0, '/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts')
import midiparse

def onset_pitch(data):
    notes, pedal, info = midiparse.notes_and_info(data)
    return [(n[0], n[2]) for n in notes]

def skyline(op, win=0.035):
    """Group notes whose onsets fall within `win` s of the group's first onset; keep the top pitch per group."""
    out = []
    i = 0; n = len(op)
    while i < n:
        t0 = op[i][0]; top = op[i][1]; j = i + 1
        while j < n and op[j][0] - t0 <= win:
            if op[j][1] > top: top = op[j][1]
            j += 1
        out.append((t0, top)); i = j
    return out

def ngrams(seq, n=8, ioi=False, min_distinct=3):
    """Set of hashed n-grams over the skyline. With ioi=True, append coarse IOI classes (short/medium/long)."""
    s = set()
    P = [p for _, p in seq]; T = [t for t, _ in seq]
    for i in range(len(P) - n + 1):
        g = P[i:i+n]
        if len(set(g)) < min_distinct: continue
        if ioi:
            iois = tuple(0 if T[k+1]-T[k] < 0.12 else (1 if T[k+1]-T[k] < 0.4 else 2) for k in range(i, i+n-1))
            s.add(hash((tuple(g), iois)))
        else:
            s.add(hash(tuple(g)))
    return s
