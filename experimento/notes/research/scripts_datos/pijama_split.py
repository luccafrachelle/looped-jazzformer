import sys, zipfile, csv, collections, hashlib, json
sys.path.insert(0, '/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts')
import fp, fp2
hz, kz, csvp, outdir = sys.argv[1:5]
rows = list(csv.DictReader(open(csvp, newline='', encoding='utf-8')))
H = zipfile.ZipFile(hz); K = zipfile.ZipFile(kz)
hs, ks = [], []
for r in rows:
    rel = r['midi_filepath'][len('data/midi/'):]
    hs.append(fp2.grams(fp.onset_pitch(H.read('midi/' + rel)), 6, 'abs', 0.05))
    ks.append(fp2.grams(fp.onset_pitch(K.read('midi_kong/' + rel)), 6, 'abs', 0.05))
df = collections.Counter(h for s in ks for h in s)
index = collections.defaultdict(list)
for j, s in enumerate(ks):
    for h, t in s.items():
        if df[h] <= 20: index[h].append((j, t))
edges = []
for i, s in enumerate(hs):
    bins = collections.Counter()
    for h, tq in s.items():
        for j, tr in index.get(h, ()):
            if j != i: bins[(j, round(tr - tq))] += 1
    best = collections.Counter()
    for (j, b), c in bins.items():
        tot = c + bins.get((j, b - 1), 0) + bins.get((j, b + 1), 0)
        if tot > best[j]: best[j] = tot
    for j, c in best.items():
        v = c / max(1, min(len(s), len(ks[j])))
        if v >= 0.08: edges.append((i, j, round(v, 3)))
for key in ('youtube_url', 'acoust_id', 'mb_recording_id'):
    g = collections.defaultdict(list)
    for i, r in enumerate(rows):
        if r[key]: g[r[key]].append(i)
    for v in g.values():
        for a in v[1:]: edges.append((v[0], a, key))
print('duplicate/near-duplicate track edges:', len(edges))
# union-find over albums
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b): parent[find(a)] = find(b)
alb = lambda i: (rows[i]['artist'], rows[i]['album'])
for i in range(len(rows)): find(alb(i))
for i, j, _ in edges: union(alb(i), alb(j))
groups = collections.defaultdict(list)
for i in range(len(rows)): groups[find(alb(i))].append(i)
hours = lambda idx: sum(float(rows[i]['duration_sec']) for i in idx) / 3600
tot = hours(range(len(rows)))
print('album groups after merging duplicates:', len(groups), 'of', len(set(alb(i) for i in range(len(rows)))), 'albums; total hours', round(tot, 1))
gl = sorted(groups.values(), key=lambda idx: hashlib.sha1(('|'.join(sorted(set('%s|%s' % alb(i) for i in idx)))).encode()).hexdigest())
artist_groups = collections.Counter()
for idx in groups.values():
    for a in set(rows[i]['artist'] for i in idx): artist_groups[a] += 1
assign = {}; held = collections.Counter(); split_h = collections.Counter()
for idx in gl:
    arts = set(rows[i]['artist'] for i in idx)
    h = hours(idx)
    ok = h <= 2.0 and all(artist_groups[a] - held[a] >= 2 for a in arts)   # keep >=1 album of every pianist in train
    target = None
    if ok and split_h['test'] + h <= 0.10 * tot: target = 'test'
    elif ok and split_h['val'] + h <= 0.10 * tot: target = 'val'
    else: target = 'train'
    if target != 'train':
        for a in arts: held[a] += 1
    split_h[target] += h
    for i in idx: assign[i] = target
c = collections.Counter(assign.values())
print('album-disjoint split (seen pianists): tracks', dict(c), 'hours', {k: round(v, 1) for k, v in split_h.items()})
for sp in ('train', 'val', 'test'):
    idx = [i for i in assign if assign[i] == sp]
    print('  ', sp, 'pianists', len(set(rows[i]['artist'] for i in idx)), 'albums', len(set(alb(i) for i in idx)))
cross = sum(1 for i, j, _ in edges if assign[i] != assign[j])
print('duplicate edges crossing splits after grouping:', cross)
with open(outdir + '/pijama_album_disjoint_split.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['id', 'artist', 'album', 'title', 'official_split', 'album_disjoint_split'])
    for i, r in enumerate(rows): w.writerow([r['id'], r['artist'], r['album'], r['title'], r['split'], assign[i]])
json.dump([(rows[i]['id'], rows[j]['id'], v) for i, j, v in edges], open(outdir + '/pijama_internal_duplicate_edges.json', 'w'))
print('wrote', outdir)
