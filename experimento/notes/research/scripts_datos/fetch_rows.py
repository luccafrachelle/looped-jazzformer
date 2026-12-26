# Fetch rows (with base64 MIDI) from HF datasets-server and save decoded MIDI into a new directory.
import sys, os, json, base64, urllib.request, urllib.parse, random, time
mode, outdir = sys.argv[1], sys.argv[2]
DS = 'darinchau/aria-midi-v1-pruned-ext'
os.makedirs(outdir, exist_ok=True)
def get(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read())
        except Exception as ex:
            print('retry', attempt, ex); time.sleep(5 + 5 * attempt)
    raise RuntimeError('failed ' + url)
idx = []
def save(rows, tag):
    for r in rows:
        row = r['row']; b = base64.b64decode(row['file'])
        safe = '%s_%07d.bin' % (tag, r['row_idx'])
        open(os.path.join(outdir, safe), 'wb').write(b)
        meta = {k: row[k] for k in row if k != 'file'}
        idx.append({'safe': safe, 'name': safe + '.mid', 'row_idx': r['row_idx'], 'meta': meta})
if mode == 'random':
    n_pages = int(sys.argv[3]); total = 820933
    rng = random.Random(12345)
    for p in range(n_pages):
        off = rng.randrange(0, total - 100)
        d = get('https://datasets-server.huggingface.co/rows?' + urllib.parse.urlencode(dict(dataset=DS, config='default', split='train', offset=off, length=100)))
        save(d['rows'], 'r'); print('page', p, 'offset', off, 'rows', len(d['rows']))
elif mode == 'filter':
    where = sys.argv[3]; n_pages = int(sys.argv[4]); tot = int(sys.argv[5]); rng = random.Random(54321)
    offs = [0] if tot <= 100 else sorted(rng.sample(range(0, tot - 100), n_pages)) if n_pages * 100 < tot else list(range(0, tot, 100))
    for off in offs[:n_pages]:
        d = get('https://datasets-server.huggingface.co/filter?' + urllib.parse.urlencode(dict(dataset=DS, config='default', split='train', where=where, offset=off, length=100)))
        save(d['rows'], 'f'); print('offset', off, 'rows', len(d['rows']), 'total', d.get('num_rows_total'), 'partial', d.get('partial'))
# dedupe by row_idx
seen = set(); idx2 = []
for e in idx:
    if e['row_idx'] in seen: continue
    seen.add(e['row_idx']); idx2.append(e)
json.dump(idx2, open(os.path.join(outdir, 'index.json'), 'w'))
print('saved', len(idx2), 'files to', outdir)
