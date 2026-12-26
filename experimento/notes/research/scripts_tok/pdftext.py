import sys
from pypdf import PdfReader
r = PdfReader(sys.argv[1])
pages = range(len(r.pages)) if len(sys.argv) < 3 else [int(p)-1 for p in sys.argv[2].split(",")]
for i in pages:
    print(f"=== PAGE {i+1} ===")
    print(r.pages[i].extract_text())
