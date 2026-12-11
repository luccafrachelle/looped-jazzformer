"""Free disk space between phases (PLAN §4.7): ``cleanup.py --phase 1|3|5 [--dry-run] [--root .] [--results]``.

1  the Aria tarball (data/raw/aria/*.tar.gz), only if data/corpus/aria/DONE and results/corpus_stats.md exist;
3  runs/sweep_*/final.pt, only if results/lr_choice.json exists;
5  best.pt of the FT/SCR grid runs (runs/<regime>_<arm>_lr<f>_do<p>) not chosen in a regime whose
   results/<regime>_choice.json exists. Idempotent: run it after each select_ft.
Lists what it deletes, deletes it (not with --dry-run), prints the space freed and ``df -h``. Nothing outside
the root is touched; symlinks are never followed. Exit 1 if the phase's guard is not met.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from jazzloop import ROOT

ARIA_TARBALLS = "data/raw/aria/*.tar.gz"


class Refuse(Exception):
    pass


def phase1(root: Path, results: Path) -> list[Path]:
    need = [root / "data" / "corpus" / "aria" / "DONE", results / "corpus_stats.md"]
    missing = [str(p) for p in need if not p.is_file()]
    if missing:
        raise Refuse(f"phase 1 needs {', '.join(missing)}")
    return sorted(root.glob(ARIA_TARBALLS))


def phase3(root: Path, results: Path) -> list[Path]:
    if not (results / "lr_choice.json").is_file():
        raise Refuse(f"phase 3 needs {results / 'lr_choice.json'} (run select_lr first)")
    return sorted(p for p in (root / "runs").glob("sweep_*/final.pt") if not p.parent.is_symlink())


def phase5(root: Path, results: Path) -> list[Path]:
    out = []
    for regime in ("ft", "scr"):
        ch = results / f"{regime}_choice.json"
        if not ch.is_file():
            print(f"cleanup: {ch.name} does not exist yet: {regime} untouched")
            continue
        chosen = {v["run"] for v in json.loads(ch.read_text()).values()}
        if not (root / "runs").is_dir():
            continue
        pat = re.compile(rf"^{regime}_(G8|L4|G20|Lr)_lr[0-9.e+-]+_do[0-9.]+$")
        for d in sorted((root / "runs").iterdir()):
            if pat.match(d.name) and d.is_dir() and not d.is_symlink() and d.name not in chosen:
                if (d / "best.pt").is_file():
                    out.append(d / "best.pt")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", required=True, choices=["1", "3", "5"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--results", default=None, help="default: <root>/results")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    results = Path(a.results) if a.results else root / "results"
    try:
        files = {"1": phase1, "3": phase3, "5": phase5}[a.phase](root, results)
    except Refuse as e:
        print(f"cleanup: {e}", file=sys.stderr)
        return 1
    files = [f for f in files if f.resolve().is_relative_to(root)]
    total = 0
    verb = "would delete" if a.dry_run else "deleting"
    for f in files:
        size = f.stat().st_size
        total += size
        print(f"cleanup: {verb} {f} ({size / 1e9:.3f} GB)")
        if not a.dry_run:
            f.unlink()
    print(f"cleanup: {len(files)} files, {total / 1e9:.3f} GB {'would be ' if a.dry_run else ''}freed")
    subprocess.run(["df", "-h", str(root)], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
