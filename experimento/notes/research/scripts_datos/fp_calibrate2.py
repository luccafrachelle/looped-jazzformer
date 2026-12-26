import sys, zipfile, csv, collections, statistics, time, re
sys.path.insert(0, '/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts')
import fp, fp2
hz, kz, csvp = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]); MODE = sys.argv[5]; WIN = float(sys.argv[6]); VOTE = sys.argv[7] == '1'
rows = list(csv.DictReader(open(csvp, newline='', encoding='utf-8')))
def norm(t):
    t = t.lower(); t = re.sub(r'\(.*?\)|\[.*?\]', ' ', t); t = re.sub(r' - .*$', ' ', t)
    t = re.sub(r'[^a-z0-9 ]', ' ', t); t = re.sub(r'\b(no|live|take|version|remaster(ed)?|reprise)\b', ' ', t)
    return ' '.join(t.split())
H = zipfile.ZipFile(hz); K = zipfile.ZipFile(kz)
hs, ks = [], []
for r in rows:
    rel = r['midi_filepath'][len('data/'):]
    hs.append(fp2.grams(fp.onset_pitch(H.read(rel)), N, MODE, WIN))
    ks.append(fp2.grams(fp.onset_pitch(K.read('midi_kong/' + rel[len('midi/'):])), N, MODE, WIN))
df = collections.Counter(h for s in ks for h in s)
MAXDF = 20
index = collections.defaultdict(list)
for j, s in enumerate(ks):
    for h, t in s.items():
        if df[h] <= MAXDF: index[h].append((j, t))
pos = []; neg_clean = []; neg_any = []; flagged = []
for i, s in enumerate(hs):
    if VOTE:
        bins = collections.Counter()
        for h, tq in s.items():
            for j, tr in index.get(h, ()):
                bins[(j, round((tr - tq) / 1.0))] += 1
        cnt = collections.Counter()
        for (j, b), c in bins.items():
            # allow +-1 bin tolerance by summing neighbours lazily: take max over bin of (c + neighbours)
            tot = c + bins.get((j, b - 1), 0) + bins.get((j, b + 1), 0)
            if tot > cnt[j]: cnt[j] = tot
    else:
        cnt = collections.Counter()
        for h in s:
            for j, _ in index.get(h, ()): cnt[j] += 1
    def cont(j): return cnt[j] / max(1, min(len(s), len(ks[j])))
    pos.append(cont(i))
    bc = 0.0; bca = 0.0
    for j in cnt:
        if j == i: continue
        c = cont(j)
        same_tune_artist = rows[i]['artist'] == rows[j]['artist'] and (norm(rows[i]['title']) == norm(rows[j]['title']) or rows[i]['youtube_url'] == rows[j]['youtube_url'] or (rows[i]['acoust_id'] and rows[i]['acoust_id'] == rows[j]['acoust_id']))
        if c > bca: bca = c
        if not same_tune_artist and c > bc: bc = c
        if c >= 0.1: flagged.append((round(c, 3), i, j, same_tune_artist))
    neg_clean.append(bc); neg_any.append(bca)
q = statistics.quantiles(pos, n=100); qn = statistics.quantiles(neg_clean, n=1000); qa = statistics.quantiles(neg_any, n=1000)
print(f'N={N} mode={MODE} win={WIN} vote={VOTE}')
print(f'  POS same recording (H vs K): median {statistics.median(pos):.3f} p1 {q[0]:.3f} p5 {q[4]:.3f} p10 {q[9]:.3f}')
print(f'  NEG hardest per file, excluding same-artist-same-title/same-url/same-acoustid: median {statistics.median(neg_clean):.4f} p99 {qn[989]:.3f} p99.9 {qn[998]:.3f} max {max(neg_clean):.3f}')
print(f'  NEG hardest per file, any other recording: p99 {qa[989]:.3f} max {max(neg_any):.3f}')
for thr in (0.03, 0.05, 0.08, 0.10, 0.15, 0.2):
    fn = sum(1 for p in pos if p < thr); fpc = sum(1 for c in neg_clean if c >= thr)
    print(f'   thr {thr:.2f}: missed positives {fn}/{len(pos)} ({100*fn/len(pos):.1f}%); files with a clean negative >= thr {fpc}/{len(pos)} ({100*fpc/len(pos):.2f}%)')
flagged.sort(reverse=True); seen = set(); k = 0
for c, i, j, st in flagged:
    key = tuple(sorted((i, j)))
    if key in seen or st: continue
    seen.add(key); k += 1
    if k > 8: break
    a, b = rows[i], rows[j]
    print(f'     clean-neg {c:.3f} [{a["artist"]} | {a["album"][:30]} | {a["title"][:30]}] <-> [{b["artist"]} | {b["album"][:30]} | {b["title"][:30]}]')
