import json, sys, collections, statistics
d = json.load(open(sys.argv[1]))
print('file_ids (source audio files):', len(d))
nseg = sum(len(v.get('audio_scores', {})) for v in d.values())
print('segments (MIDI files):', nseg)
cat_present = collections.Counter()
for v in d.values():
    for k in v.get('metadata', {}): cat_present[k] += 1
print('metadata categories present (count of file_ids):')
for k, c in cat_present.most_common(): print('   ', k, c, f'{100*c/len(d):.1f}%')
g_files = collections.Counter(); g_segs = collections.Counter()
for v in d.values():
    g = v.get('metadata', {}).get('genre', '<none>')
    g_files[g] += 1; g_segs[g] += len(v.get('audio_scores', {}))
print('genre: file_ids / segments')
for g, c in g_files.most_common(): print('   ', g, c, g_segs[g], f'{100*g_segs[g]/nseg:.2f}% of segs')
# value types
types = collections.Counter()
for v in d.values():
    for k, x in v.get('metadata', {}).items(): types[(k, type(x).__name__)] += 1
print('value types', types)
scores = [s for v in d.values() for s in v.get('audio_scores', {}).values()]
print('audio_scores: n', len(scores), 'min', min(scores), 'max', max(scores), 'mean', round(statistics.mean(scores),4), 'deciles', [round(q,3) for q in statistics.quantiles(scores, n=10)])
jz = {k: v for k, v in d.items() if v.get('metadata', {}).get('genre') == 'jazz'}
js = [s for v in jz.values() for s in v.get('audio_scores', {}).values()]
print('jazz audio_scores: n', len(js), 'mean', round(statistics.mean(js),4), 'frac>=0.9', round(sum(1 for s in js if s>=0.9)/len(js),3), 'frac>=0.95', round(sum(1 for s in js if s>=0.95)/len(js),3))
perf = collections.Counter(v['metadata'].get('performer', '<none>') for v in jz.values())
print('jazz top performers:', perf.most_common(60))
comp = collections.Counter(v['metadata'].get('composer', '<none>') for v in jz.values())
print('jazz top composers:', comp.most_common(30))
form = collections.Counter(v['metadata'].get('form', '<none>') for v in jz.values())
print('jazz forms:', form.most_common(15))
print('segments per file_id (all):', collections.Counter(min(len(v.get('audio_scores', {})),6) for v in d.values()))
ids = sorted(int(k) for k in d)
print('file_id range', ids[0], ids[-1])
# sample raw jazz entries
for k in list(jz)[:8]: print('  sample jazz', k, json.dumps(jz[k]))
