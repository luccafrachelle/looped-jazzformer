# Are note durations already sustain-extended, and what does folding CC64 (Music Transformer rule) do?
# Usage: python -I pedal_compare.py [--tok N] [--ref LABEL[,LABEL...]] [--max-press S] LABEL=PATH [LABEL=PATH ...]
#   PATH = a MIDI file, a directory (recursive *.mid/*.midi/*.bin) or a .zip (members *.mid/*.midi).
#   Pedal intervals are rebuilt from raw CC64 (value >= 64 = down), all tracks merged.
#   --tok N: also tokenize N random files per corpus (seed 0, only 120-BPM files) with the recommended
#            MidiTok TSD config, without and with sustain-pedal tokens, and report tokens/note.
#   --max-press S: when folding, ignore pedal presses longer than S seconds (default: fold all).
import sys, os, glob, zipfile, random
import numpy as np
from symusic import Score

def sources(path):
    if path.endswith(".zip"):
        z = zipfile.ZipFile(path)
        for n in sorted(z.namelist()):
            if n.lower().endswith((".mid", ".midi")):
                yield n, z.read(n)
    elif os.path.isdir(path):
        for p in sorted(glob.glob(os.path.join(path, "**", "*"), recursive=True)):
            if p.lower().endswith((".mid", ".midi", ".bin")):
                yield p, open(p, "rb").read()
    else:
        yield path, open(path, "rb").read()

def pedal_intervals(score_sec, t_end):
    ev = sorted((c.time, c.value >= 64) for tr in score_sec.tracks for c in tr.controls if c.number == 64)
    st, en, down = [], [], None
    for t, d in ev:
        if d and down is None: down = t
        elif not d and down is not None:
            if t > down: st.append(down); en.append(t)
            down = None
    if down is not None and t_end > down: st.append(down); en.append(t_end)
    return np.array(st), np.array(en)

def fold(on, off, pitch, st, en):
    """MT rule: an offset inside a pedal-down span moves to the pedal release, capped at the next onset of
    the same pitch (never shortened). Same logic as fold_pedal() in recommended_cfg.py, vectorized."""
    f = off.copy()
    if len(st):
        i = np.searchsorted(st, off, side="right") - 1
        m = (i >= 0) & (off < en[np.maximum(i, 0)])
        f[m] = en[i[m]]
    order = np.lexsort((on, pitch)); nxt = np.full(len(on), np.inf)
    same = pitch[order][1:] == pitch[order][:-1]
    nxt[order[:-1]] = np.where(same, on[order][1:], np.inf)
    cap = (f > nxt) & (nxt > on)
    f[cap] = np.maximum(nxt[cap], off[cap])
    return f

DVALS = np.concatenate([np.arange(1, 201) * 0.01, 2.0 + np.arange(1, 81) * 0.05])  # TSD Duration values (s), 280
def dur_hist(d):
    j = np.clip(np.searchsorted(DVALS, d), 1, len(DVALS) - 1)
    j = np.where(np.abs(DVALS[j - 1] - d) <= np.abs(DVALS[j] - d), j - 1, j)
    return np.bincount(j, minlength=len(DVALS)).astype(float)

def js_bits(a, b):
    p, q = a / a.sum(), b / b.sum(); m = (p + q) / 2
    kl = lambda x, y: np.sum(x[x > 0] * np.log2(x[x > 0] / y[x > 0]))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)

def coverage(points, w, t_end):
    """Fraction of [0, t_end] within +-w of any point (chance level for offset/release alignment)."""
    if not len(points) or t_end <= 0: return 0.0
    a = np.clip(points - w, 0, t_end); b = np.clip(points + w, 0, t_end); tot = 0.0; cs, ce = a[0], b[0]
    for x, y in zip(a[1:], b[1:]):
        if x > ce: tot += ce - cs; cs, ce = x, y
        else: ce = max(ce, y)
    return (tot + ce - cs) / t_end

args = sys.argv[1:]; ntok = 0; ref = None; maxp = np.inf
if "--max-press" in args: k = args.index("--max-press"); maxp = float(args[k + 1]); del args[k:k + 2]
if "--tok" in args: k = args.index("--tok"); ntok = int(args[k + 1]); del args[k:k + 2]
if "--ref" in args: k = args.index("--ref"); ref = args[k + 1]; del args[k:k + 2]
corpora = [a.split("=", 1) for a in args]; refs = (ref or corpora[0][0]).split(",")
hists = {}
if ntok:
    from miditok import TSD, TokenizerConfig
    base = dict(pitch_range=(21, 108), beat_res={(0, 4): 50, (4, 12): 10}, num_velocities=25,
                special_tokens=["PAD", "BOS", "EOS"], use_velocities=True, use_time_signatures=False,
                use_tempos=False, use_chords=False, use_rests=False, use_programs=False,
                use_pitchdrum_tokens=False, remove_duplicated_notes=True, encode_ids_split="no")
    toks = {ped: TSD(TokenizerConfig(use_sustain_pedals=ped, **base)) for ped in (False, True)}

for label, path in corpora:
    files = list(sources(path))
    S = dict(files=0, files_ped=0, notes=0, notes_ped=0, inside=0, changed=0, al12=0, al50=0, ch12=0.0, ch50=0.0,
             under_al50=0, under_n=0, f_al12=0, f_al50=0, e50=0, e500=0, pfrac=[], presses=0, minutes=0.0, plen=[], ext=[], d0=[], d1=[], dur_under=[], dur_free=[])
    for name, data in files:
        try: sc = Score.from_midi(data).to("second")
        except Exception as e: print(f"  skip {name}: {type(e).__name__}", file=sys.stderr); continue
        nn = [n for tr in sc.tracks if not tr.is_drum for n in tr.notes]
        if not nn: continue
        on = np.array([n.time for n in nn]); off = np.array([n.time + n.duration for n in nn])
        pitch = np.array([n.pitch for n in nn]); t_end = float(off.max())
        st, en = pedal_intervals(sc, t_end); keep = (en - st) <= maxp
        f = fold(on, off, pitch, st[keep], en[keep]); ext = f - off
        S["files"] += 1; S["notes"] += len(nn); S["d0"].append(off - on); S["d1"].append(f - on)
        S["minutes"] += t_end / 60
        if len(st):
            S["files_ped"] += 1; S["notes_ped"] += len(nn); S["presses"] += len(st); S["plen"].append(en - st)
            S["pfrac"].append((en - st).sum() / t_end)
            i = np.searchsorted(st, off, side="right") - 1
            S["inside"] += int(np.sum((i >= 0) & (off < en[np.maximum(i, 0)] - 0.05)))
            S["changed"] += int(np.sum(ext > 0.01)); S["ext"].append(ext[ext > 0.01])
            j = np.clip(np.searchsorted(en, off), 1, len(en) - 1) if len(en) > 1 else np.zeros(len(off), int)
            dist = np.minimum(np.abs(off - en[j]), np.abs(off - en[np.maximum(j - 1, 0)]))
            S["al12"] += int(np.sum(dist <= 0.012)); S["al50"] += int(np.sum(dist <= 0.05))
            S["e50"] += int(np.sum(ext > 0.05)); S["e500"] += int(np.sum(ext > 0.5))
            jf = np.clip(np.searchsorted(en, f), 1, len(en) - 1) if len(en) > 1 else np.zeros(len(f), int)
            fd = np.minimum(np.abs(f - en[jf]), np.abs(f - en[np.maximum(jf - 1, 0)]))
            S["f_al12"] += int(np.sum(fd <= 0.012)); S["f_al50"] += int(np.sum(fd <= 0.05))
            S["ch12"] += coverage(en, 0.012, t_end) * len(nn); S["ch50"] += coverage(en, 0.05, t_end) * len(nn)
            k = np.searchsorted(st, on, side="right") - 1; under = (k >= 0) & (on < en[np.maximum(k, 0)])
            S["under_n"] += int(under.sum()); S["under_al50"] += int(np.sum(under & (dist <= 0.05)))
            S["dur_under"].append((off - on)[under]); S["dur_free"].append((off - on)[~under])
    d0 = np.concatenate(S["d0"]); d1 = np.concatenate(S["d1"]); P = lambda x: np.percentile(x, [10, 25, 50, 75, 90, 99])
    hists[label] = (dur_hist(d0), dur_hist(d1))
    print(f"== {label}: {S['files']} files ({S['files_ped']} with CC64), {S['notes']:,} notes, {S['minutes']/60:.1f} h")
    if S["files_ped"]:
        npd = S["notes_ped"]; ext = np.concatenate(S["ext"]); cat = lambda k: np.concatenate(S[k])
        print(f"   pedal: down {np.mean(S['pfrac']):.1%} of time (file mean), {S['presses']/S['minutes']:.1f} presses/min, "
              f"median press {np.median(cat('plen')):.2f} s")
        print(f"   offsets >50 ms before a pedal release (inside a down span): {S['inside']/npd:.1%}")
        print(f"   offsets within 12 ms / 50 ms of a pedal release: {S['al12']/npd:.1%} / {S['al50']/npd:.1%} "
              f"(chance {S['ch12']/npd:.1%} / {S['ch50']/npd:.1%}); notes with onset under pedal: {S['under_al50']/max(S['under_n'],1):.1%} within 50 ms")
        print(f"   median duration, onset under pedal vs not: {np.median(cat('dur_under')):.3f} vs {np.median(cat('dur_free')):.3f} s "
              f"({S['under_n']/npd:.1%} of notes start under pedal)")
        print(f"   folding (MT rule) extends {S['changed']/npd:.1%} of notes by >10 ms, {S['e50']/npd:.1%} by >50 ms, {S['e500']/npd:.1%} by >0.5 s; "
              f"extension among changed p50/p90 +{np.median(ext) if len(ext) else 0:.2f}/+{np.percentile(ext, 90) if len(ext) else 0:.2f} s, "
              f"mean +{np.mean(ext) if len(ext) else 0:.2f} s; after folding {S['f_al12']/npd:.1%} / {S['f_al50']/npd:.1%} of offsets within 12/50 ms of a release")
    print("   duration p10/25/50/75/90/99 (s) as-is:  " + " ".join(f"{x:.3f}" for x in P(d0)) + f"  >6 s: {np.mean(d0 > 6):.2%}")
    print("   duration p10/25/50/75/90/99 (s) folded: " + " ".join(f"{x:.3f}" for x in P(d1)) + f"  >6 s: {np.mean(d1 > 6):.2%}")
    if ntok:
        rnd = random.Random(0); pick = rnd.sample(files, min(ntok, len(files))); cnt = {False: 0, True: 0}; nn_t = 0; skipped = 0
        for name, data in pick:
            s = Score.from_midi(data)
            if any(abs(t.qpm - 120) > 1e-3 for t in s.tempos): skipped += 1; continue
            nn_t += sum(len(tr.notes) for tr in s.tracks if not tr.is_drum)
            for ped in (False, True):
                cnt[ped] += sum(len(t.ids) for t in toks[ped].encode(s))
        if nn_t:
            print(f"   TSD tokens/note on {len(pick)-skipped} files: {cnt[False]/nn_t:.2f} without pedal tokens, "
                  f"{cnt[True]/nn_t:.2f} with (+{(cnt[True]-cnt[False])/nn_t:.2f}); skipped (tempo != 120) {skipped}")

for ref in refs:
    print(f"\nJS divergence (bits) of the TSD Duration-token distribution vs {ref}:")
    for label, (h0, h1) in hists.items():
        if label == ref: continue
        r0, r1 = hists[ref]
        print(f"   {label:14s} neither folded {js_bits(r0, h0):.4f} | only {label} folded {js_bits(r0, h1):.4f} | "
              f"both folded {js_bits(r1, h1):.4f}")
