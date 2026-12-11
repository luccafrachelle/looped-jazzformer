import sys, zipfile, csv, collections, statistics, time
sys.path.insert(0, '/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts')
import fp
hz, kz, csvp = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]); IOI = sys.argv[5] == '1'
rows = list(csv.DictReader(open(csvp, newline='', encoding='utf-8')))
H = zipfile.ZipFile(hz); K = zipfile.ZipFile(kz)
t0 = time.time()
hs, ks = [], []
for r in rows:
    rel = r['midi_filepath'][len('data/'):]          # midi/studio/...
    hs.append(fp.ngrams(fp.skyline(fp.onset_pitch(H.read(rel))), N, IOI))
    ks.append(fp.ngrams(fp.skyline(fp.onset_pitch(K.read('midi_kong/' + rel[len('midi/'):]))), N, IOI))
print('fingerprinted', len(rows), 'pairs in', round(time.time() - t0), 's; mean |H|', round(statistics.mean(len(s) for s in hs)), 'mean |K|', round(statistics.mean(len(s) for s in ks)))
# inverted index over K with document-frequency filter
df = collections.Counter(h for s in ks for h in s)
MAXDF = 20
index = collections.defaultdict(list)
for j, s in enumerate(ks):
    for h in s:
        if df[h] <= MAXDF: index[h].append(j)
pos = []; neg_max = []; neg_all_hi = []
for i, s in enumerate(hs):
    cnt = collections.Counter()
    for h in s:
        if df.get(h, 0) <= MAXDF:
            for j in index.get(h, ()): cnt[j] += 1
    def cont(j): return cnt[j] / max(1, min(len(s), len(ks[j])))
    pos.append(cont(i))
    best = (0.0, None)
    for j in cnt:
        if j == i: continue
        c = cont(j)
        if c > best[0]: best = (c, j)
        if c >= 0.05: neg_all_hi.append((round(c, 3), i, j))
    neg_max.append(best)
q = statistics.quantiles(pos, n=100)
print(f'N={N} IOI={IOI}  POSITIVE (same recording, Hawthorne vs Kong) containment: mean {statistics.mean(pos):.3f} median {statistics.median(pos):.3f} p1 {q[0]:.3f} p5 {q[4]:.3f} min {min(pos):.3f}')
nm = [b[0] for b in neg_max]
qn = statistics.quantiles(nm, n=1000)
print(f'   HARDEST NEGATIVE per file (max over 2776 other recordings): median {statistics.median(nm):.3f} p99 {qn[989]:.3f} p99.9 {qn[998]:.3f} max {max(nm):.3f}')
for thr in (0.05, 0.08, 0.10, 0.15, 0.2, 0.3):
    fn = sum(1 for p in pos if p < thr); fpc = sum(1 for c in nm if c >= thr)
    print(f'   thr {thr:.2f}: positives below thr {fn}/{len(pos)}; files whose hardest negative >= thr {fpc}/{len(nm)}')
neg_all_hi.sort(reverse=True)
print('   top cross-recording matches (possible true duplicates inside PiJAMA):')
seen = set()
for c, i, j in neg_all_hi[:25]:
    key = tuple(sorted((i, j)))
    if key in seen: continue
    seen.add(key)
    a, b = rows[i], rows[j]
    print(f'     {c:.3f}  [{a["artist"]} | {a["album"][:40]} | {a["title"][:40]} | {a["split"]}]  <->  [{b["artist"]} | {b["album"][:40]} | {b["title"][:40]} | {b["split"]}]')
