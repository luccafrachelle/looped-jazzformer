import sys, re, zlib
raw = open(sys.argv[1], 'rb').read()
pat = re.compile(rb'stream\r?\n(.*?)\r?\nendstream', re.S)
texts = []
for m in pat.finditer(raw):
    try:
        d = zlib.decompress(m.group(1))
    except Exception:
        continue
    # collect text from TJ/Tj operators
    parts = []
    for tj in re.finditer(rb'\[(.*?)\]\s*TJ|\((.*?)\)\s*Tj', d, re.S):
        seg = tj.group(1) if tj.group(1) is not None else b'(' + tj.group(2) + b')'
        for s in re.finditer(rb'\(((?:\\.|[^\\)])*)\)|(-?\d+\.?\d*)', seg):
            if s.group(1) is not None:
                parts.append(s.group(1).decode('latin-1'))
            elif s.group(2) and float(s.group(2)) < -200:
                parts.append(' ')
    if parts: texts.append(''.join(parts))
full = '\n'.join(texts)
for kw in sys.argv[2:]:
    for m in re.finditer(kw, full, re.I):
        s = max(0, m.start() - 200); e = min(len(full), m.end() + 200)
        print('...', full[s:e].replace('\n', ' '), '...\n')
