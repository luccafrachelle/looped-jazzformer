import sys, glob, random, collections, time
import numpy as np
from symusic import Score
import miditok
from miditok import TokenizerConfig
from ariautils.midi import MidiDict
from ariautils.tokenizer import AbsTokenizer, RelTokenizer

root = sys.argv[1]; n_files = int(sys.argv[2])
paths = sorted(glob.glob(root + "/**/*.midi", recursive=True))
random.seed(0); sample = random.sample(paths, n_files)

def notes_sec(score):
    ss = score.to("second")
    return sorted((n.time, n.pitch, n.duration, n.velocity) for tr in ss.tracks for n in tr.notes)

res = collections.defaultdict(lambda: [0, 0, 0.0, [], 0])  # tokens, notes, seconds, onset errs, decoded notes
t0 = time.time()
# Aria
abs_tok, rel_tok = AbsTokenizer(), RelTokenizer()
for p in sample:
    md = MidiDict.from_midi(p)
    n = len(md.note_msgs)
    sc = Score(p); secs = sc.to("second").end()
    for name, tok in (("aria_abs", abs_tok), ("aria_rel", rel_tok)):
        seq = tok.tokenize(md)
        r = res[name]; r[0] += len(seq); r[1] += n; r[2] += secs
print(f"aria done {time.time()-t0:.1f}s", flush=True)

CONFIGS = {
 "TSD_10ms_noTS": ("TSD", dict(beat_res={(0,4):50,(4,12):10}, use_time_signatures=False)),
 "TSD_10ms_noTS_pedal": ("TSD", dict(beat_res={(0,4):50,(4,12):10}, use_time_signatures=False, use_sustain_pedals=True)),
 "TSD_default_TS(3.1 default)": ("TSD", dict()),
 "REMI_hires48_noTS": ("REMI", dict(beat_res={(0,4):48,(4,12):12}, use_time_signatures=False)),
 "REMI_hires48_TS(3.1 default)": ("REMI", dict(beat_res={(0,4):48,(4,12):12})),
 "MIDILike_10ms_noTS": ("MIDILike", dict(beat_res={(0,4):50,(4,12):10}, use_time_signatures=False)),
 "PerTok_mt30_noTS": ("PerTok", dict(beat_res={(0,4):4,(0,4.0):3}, use_microtiming=True, ticks_per_quarter=480, max_microtiming_shift=0.25, num_microtiming_bins=30, use_time_signatures=False)),
}
toks = {}
for name, (cls, kw) in CONFIGS.items():
    tok = getattr(miditok, cls)(TokenizerConfig(**kw)); toks[name] = tok
    for p in sample:
        sc = Score(p)
        ref = notes_sec(sc)
        ts = tok.encode(sc)
        nt = sum(len(t.ids) for t in ts) if isinstance(ts, list) else len(ts.ids)
        r = res[name]; r[0] += nt; r[1] += len(ref); r[2] += sc.to("second").end()
        if len(r[3]) < 30:
            dec = notes_sec(tok.decode(ts))
            m = min(len(dec), len(ref)); r[4] += len(dec)
            r[3].append(np.abs(np.array([d[0] for d in dec[:m]]) - np.array([x[0] for x in ref[:m]])) * 1000)
    print(f"{name} done {time.time()-t0:.1f}s vocab={len(tok)}", flush=True)

print("\nRESULTS on", n_files, "PiJAMA files")
for name, (nt, nn, secs, errs, ndec) in res.items():
    err = np.concatenate(errs) if errs else np.array([np.nan])
    vs = len(toks[name]) if name in toks else (abs_tok.vocab_size if name=="aria_abs" else rel_tok.vocab_size)
    print(f"{name:32s} vocab={vs:6d} tok/note={nt/nn:5.2f} tok/s={nt/secs:6.1f} tok/hour={nt/secs*3600/1e3:7.1f}k  onset_err_ms mean/p95={np.mean(err):.2f}/{np.percentile(err,95):.2f}")
