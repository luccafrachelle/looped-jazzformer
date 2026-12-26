import csv, sys, collections, statistics
path = sys.argv[1]
rows = list(csv.DictReader(open(path, newline='', encoding='utf-8')))
print('n rows', len(rows))
print('columns', list(rows[0].keys()))
for r in rows[:3]:
    print({k: (v[:60] if v else v) for k, v in r.items()})
arts = collections.Counter(r['artist'] for r in rows)
albums = collections.Counter((r['artist'], r['album']) for r in rows)
albums_name = collections.Counter(r['album'] for r in rows)
print('unique artists', len(arts), 'unique (artist,album)', len(albums), 'unique album names', len(albums_name))
print('split', collections.Counter(r['split'] for r in rows))
print('recording_condition', collections.Counter(r['recording_condition'] for r in rows))
def f(x):
    try: return float(x)
    except: return float('nan')
dur = [f(r['duration_sec']) for r in rows]
ps = [f(r['performance_start_sec']) for r in rows]
pe = [f(r['performance_end_sec']) for r in rows]
print('total duration h', sum(d for d in dur if d==d)/3600)
print('total performance (end-start) h', sum((e-s) for s,e in zip(ps,pe) if s==s and e==e)/3600)
for sp in ('train','val','test'):
    sub=[r for r in rows if r['split']==sp]
    print(sp, len(sub), 'hours', round(sum(f(r['duration_sec']) for r in sub)/3600,2), 'artists', len(set(r['artist'] for r in sub)), 'albums', len(set((r['artist'],r['album']) for r in sub)))
# album overlap between splits
alb_by_split = collections.defaultdict(set)
art_by_split = collections.defaultdict(set)
for r in rows:
    alb_by_split[r['split']].add((r['artist'], r['album']))
    art_by_split[r['split']].add(r['artist'])
print('albums in both train & test', len(alb_by_split['train'] & alb_by_split['test']), 'of test albums', len(alb_by_split['test']))
print('artists in both train & test', len(art_by_split['train'] & art_by_split['test']), 'of test artists', len(art_by_split['test']))
# duplicated titles across albums (same tune by same artist)
tt = collections.Counter((r['artist'], r['title'].strip().lower()) for r in rows)
print('(artist,title) duplicates (count>1):', sum(1 for v in tt.values() if v>1), 'rows involved', sum(v for v in tt.values() if v>1))
tt2 = collections.Counter(r['title'].strip().lower() for r in rows)
print('top titles:', tt2.most_common(15))
print('top artists:', arts.most_common(15))
print('artists with <5 rows:', sum(1 for v in arts.values() if v<5))
ag=[f(r['agreement']) for r in rows if r['agreement']]
ag=[a for a in ag if a==a]
if ag: print('agreement: n', len(ag), 'mean', statistics.mean(ag), 'median', statistics.median(ag), 'min', min(ag), 'max', max(ag), 'quantiles', statistics.quantiles(ag, n=10))
yt = sum(1 for r in rows if r.get('youtube_url'))
print('rows with youtube_url', yt)
print('rows with acoust_id', sum(1 for r in rows if r.get('acoust_id') and r['acoust_id']!='nan'))
print('rows with mb_recording_id', sum(1 for r in rows if r.get('mb_recording_id') and r['mb_recording_id']!='nan'))
print('live rows with start>0', sum(1 for r,s in zip(rows,ps) if s>0), 'rows with end<dur-1', sum(1 for d,e in zip(dur,pe) if e<d-1.5))
print('duration stats (s): min', min(dur), 'median', statistics.median(dur), 'max', max(dur))
print('midi_filepath examples', [r['midi_filepath'] for r in rows[:3]])
