"""Build the TSD-10ms tokenizer and save it to data/tokenizer/tsd10ms.json."""
import sys
from pathlib import Path

from jazzloop.tokenizer import build_tokenizer


def main(out="data/tokenizer/tsd10ms.json") -> int:
    tsd = build_tokenizer()
    if len(tsd) != 676:
        print(f"unexpected vocabulary size {len(tsd)}", file=sys.stderr)
        return 1
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tsd.save(out)
    print(f"saved {out} (vocab {len(tsd)})")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
