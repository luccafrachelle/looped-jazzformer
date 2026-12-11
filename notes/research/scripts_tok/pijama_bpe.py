import sys, glob, random, time
from pathlib import Path
from symusic import Score
import miditok
from miditok import TokenizerConfig

root = sys.argv[1]
paths = sorted(glob.glob(root + "/**/*.midi", recursive=True))
random.seed(1); random.shuffle(paths)
train, test = [Path(p) for p in paths[:400]], paths[400:500]
for split in ("bar",):
  for vs in (2000, 8000):
    tok = miditok.TSD(TokenizerConfig(beat_res={(0,4):50,(4,12):10}, use_time_signatures=False, encode_ids_split=split))
    base = len(tok)
    t0 = time.time(); tok.train(vocab_size=vs, model="BPE", files_paths=train); tt = time.time() - t0
    n_base = n_bpe = n_notes = 0
    for p in test:
        sc = Score(p)
        ts = tok.encode(sc, encode_ids=False)
        ts = ts[0] if isinstance(ts, list) else ts
        n_base += len(ts.ids)
        tok.encode_token_ids(ts)
        n_bpe += len(ts.ids)
        n_notes += sum(len(tr.notes) for tr in sc.tracks)
    print(f"split={split} vocab {base}->{len(tok)} train_time={tt:.1f}s (400 files)  base tok/note={n_base/n_notes:.2f}  BPE tok/note={n_bpe/n_notes:.2f}  compression={n_base/n_bpe:.2f}x", flush=True)
