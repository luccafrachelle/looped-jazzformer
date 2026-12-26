# Stream-decompress a truncated .tar.gz prefix and list tar members (no extraction to disk).
import sys, zlib
path = sys.argv[1]
max_list = int(sys.argv[2]) if len(sys.argv) > 2 else 50
dump_dir = sys.argv[3] if len(sys.argv) > 3 else None
raw = open(path, 'rb').read()
d = zlib.decompressobj(16 + zlib.MAX_WBITS)
data = d.decompress(raw)
print('compressed bytes', len(raw), 'decompressed bytes', len(data))
pos = 0; n = 0; members = []
while pos + 512 <= len(data):
    hdr = data[pos:pos+512]
    if hdr == b'\0' * 512:
        print('end-of-archive block at', pos); break
    name = hdr[0:100].split(b'\0', 1)[0].decode('utf-8', 'replace')
    prefix = hdr[345:500].split(b'\0', 1)[0].decode('utf-8', 'replace')
    if prefix: name = prefix + '/' + name
    size_field = hdr[124:136]
    try:
        size = int(size_field.split(b'\0', 1)[0].strip() or b'0', 8)
    except ValueError:
        print('bad size field', size_field); break
    typeflag = hdr[156:157]
    complete = pos + 512 + size <= len(data)
    members.append((name, size, typeflag, complete, pos + 512))
    pos += 512 + ((size + 511) // 512) * 512
    n += 1
print('members parsed', len(members), 'complete', sum(1 for m in members if m[3]))
for m in members[:max_list]: print(m[2], m[0], m[1], 'complete' if m[3] else 'TRUNCATED')
import collections
print('typeflags', collections.Counter(m[2] for m in members))
print('dirs', collections.Counter(m[0].rsplit('/',1)[0] for m in members if m[2] in (b'0', b'\0')).most_common(10))
if dump_dir:
    import os, json
    # write complete regular .mid members as numbered files with safe names (no path components from the archive)
    os.makedirs(dump_dir, exist_ok=True)
    idx = []
    for i, (name, size, tf, comp, off) in enumerate(members):
        if comp and tf in (b'0', b'\0'):
            safe = 'm%06d.bin' % i
            open(os.path.join(dump_dir, safe), 'wb').write(data[off:off+size])
            idx.append({'safe': safe, 'name': name, 'size': size})
    json.dump(idx, open(os.path.join(dump_dir, 'index.json'), 'w'))
    print('dumped', len(idx))
