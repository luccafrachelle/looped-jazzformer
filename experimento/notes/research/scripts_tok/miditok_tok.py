import sys, collections, traceback
import numpy as np
from symusic import Score
import miditok
from miditok import TokenizerConfig

def onsets_sec(score):
    s = score.to("second")
    out = []
    for tr in s.tracks:
        out += [(n.time, n.pitch, n.duration, n.velocity) for n in tr.notes]
    out.sort()
    return np.array(out) if out else np.zeros((0,4))

def count_tokens(toks):
    if isinstance(toks, list):  # list of TokSequence
        return sum(len(t.ids) for t in toks), sum((len(t.tokens) for t in toks)), toks[0]
    return len(toks.ids), len(toks.tokens), toks

def type_hist(tokseq):
    c = collections.Counter()
    for t in tokseq.tokens:
        if isinstance(t, list):
            c["compound"] += 1
        else:
            c[t.split("_")[0]] += 1
    return dict(c.most_common())

CONFIGS = {
 "REMI default (beat_res {(0,4):8,(4,12):4}, 32 vel)": ("REMI", dict()),
 "REMI hi-res (beat_res {(0,4):48,(4,12):12})": ("REMI", dict(beat_res={(0,4):48,(4,12):12})),
 "TSD default": ("TSD", dict()),
 "TSD 10ms@120bpm (beat_res {(0,4):50,(4,12):10})": ("TSD", dict(beat_res={(0,4):50,(4,12):10})),
 "TSD 10ms + sustain pedal tokens": ("TSD", dict(beat_res={(0,4):50,(4,12):10}, use_sustain_pedals=True)),
 "MIDILike 10ms@120bpm": ("MIDILike", dict(beat_res={(0,4):50,(4,12):10})),
 "Structured default": ("Structured", dict()),
 "PerTok (beat_res 4+3, microtiming 30 bins, tpq 480)": ("PerTok", dict(beat_res={(0,4):4,(0,4.0):3}, use_microtiming=True, ticks_per_quarter=480, max_microtiming_shift=0.25, num_microtiming_bins=30)),
 "PerTok + position toks": ("PerTok", dict(beat_res={(0,4):4,(0,4.0):3}, use_microtiming=True, ticks_per_quarter=480, max_microtiming_shift=0.25, num_microtiming_bins=30, use_position_toks=True)),
 "CPWord default": ("CPWord", dict()),
 "Octuple default": ("Octuple", dict()),
}

for path in sys.argv[1:]:
    score = Score(path)
    ref = onsets_sec(score)
    n_notes = len(ref)
    dur = score.to("second").end()
    print(f"FILE {path} notes={n_notes} dur_s={dur:.1f} notes/s={n_notes/dur:.2f}")
    for name, (cls, kw) in CONFIGS.items():
        try:
            cfg = TokenizerConfig(**kw)
            tok = getattr(miditok, cls)(cfg)
            toks = tok.encode(score)
            n_ids, n_toks, first = count_tokens(toks)
            dec = tok.decode(toks)
            out = onsets_sec(dec)
            m = min(len(out), len(ref))
            err = np.abs(out[:m,0]-ref[:m,0])*1000 if m else np.array([np.nan])
            print(f"  {name}: vocab={len(tok)} tokens={n_toks} tok/note={n_toks/n_notes:.2f} tok/s={n_toks/dur:.1f} decoded_notes={len(out)} onset_err_ms(mean/p95)={np.mean(err):.1f}/{np.percentile(err,95):.1f}")
            print("      types:", type_hist(first))
        except Exception as e:
            print(f"  {name}: ERROR {type(e).__name__}: {e}")
