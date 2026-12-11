import sys, os, json, zipfile, csv, collections, statistics
sys.path.insert(0, '/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts')
import fp, fp2
hz, kz, csvp = sys.argv[1], sys.argv[2], sys.argv[3]
qdirs = sys.argv[4:]
rows = list(csv.DictReader(open(csvp, newline='', encoding='utf-8')))
H = zipfile.ZipFile(hz); K = zipfile.ZipFile(kz)
CFG = [('N6vote', 6, 0.05, True, 0.08), ('N8', 8, 0.035, False, 0.10)]
refs = {}
for name, n, win, vote, thr in CFG:
    for src, Z, pre in (('H', H, 'midi/'), ('K', K, 'midi_kong/')):
        fps = []
        for r in rows:
            rel = r['midi_filepath'][len('data/midi/'):]
            fps.append(fp2.grams(fp.onset_pitch(Z.read(pre + rel)), n, 'abs', win))
        df = collections.Counter(h for s in fps for h in s)
        index = collections.defaultdict(list)
        for j, s in enumerate(fps):
            for h, t in s.items():
                if df[h] <= 20: index[h].append((j, t))
        refs[(name, src)] = (fps, index, df)
def score(qfp, fps, index, df, vote):
    if vote:
        bins = collections.Counter()
        for h, tq in qfp.items():
            for j, tr in index.get(h, ()): bins[(j, round((tr - tq) / 1.0))] += 1
        cnt = collections.Counter()
        for (j, b), c in bins.items():
            tot = c + bins.get((j, b - 1), 0) + bins.get((j, b + 1), 0)
            if tot > cnt[j]: cnt[j] = tot
    else:
        cnt = collections.Counter()
        for h in qfp:
            for j, _ in index.get(h, ()): cnt[j] += 1
    best = (0.0, None)
    for j, c in cnt.items():
        v = c / max(1, min(len(qfp), len(fps[j])))
        if v > best[0]: best = (v, j)
    return best
for qd in qdirs:
    idx = json.load(open(os.path.join(qd, 'index.json')))
    res = []
    for e in idx:
        data = open(os.path.join(qd, e['safe']), 'rb').read()
        op = fp.onset_pitch(data)
        out = {}
        for name, n, win, vote, thr in CFG:
            q = fp2.grams(op, n, 'abs', win)
            bh = score(q, *refs[(name, 'H')], vote); bk = score(q, *refs[(name, 'K')], vote)
            out[name] = max(bh, bk, key=lambda x: x[0])
        res.append((e, out))
    print('==', qd, 'files', len(res))
    for name, n, win, vote, thr in CFG:
        hits = [(o[name][0], o[name][1], e) for e, o in res if o[name][0] >= thr]
        vals = [o[name][0] for e, o in res]
        print(f'  {name} thr {thr}: {len(hits)}/{len(res)} files matched ({100*len(hits)/len(res):.1f}%); score median {statistics.median(vals):.3f}')
    both = [(o['N6vote'][0], o['N6vote'][1], o['N8'][0], e) for e, o in res if o['N6vote'][0] >= 0.08 and o['N8'][0] >= 0.10]
    print(f'  both criteria: {len(both)}/{len(res)}')
    pj_hit = collections.Counter()
    for s, j, s8, e in sorted(both, key=lambda x: -x[0]):
        pj_hit[j] += 1
    print('  distinct PiJAMA performances hit:', len(pj_hit), ' by split:', collections.Counter(rows[j]['split'] for j in pj_hit))
    for s, j, s8, e in sorted(both, key=lambda x: -x[0])[:12]:
        r = rows[j]; m = e['meta']
        print(f'    {s:.3f}/{s8:.3f}  Aria[row {e["row_idx"]} genre={m.get("genre")} perf={m.get("performer")} comp={m.get("composer")}]  ->  PiJAMA[{r["artist"]} | {r["album"][:35]} | {r["title"][:35]} | {r["split"]}]')
