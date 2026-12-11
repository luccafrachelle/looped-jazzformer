"""Fix the H5 mode at the end of Phase 1 (PLAN §16, decision 1): the user's choice, recorded before any real run.

usage: set_h5_mode.py --mode confirmatory|exploratory [--force]

Refuses (exit 1, writes nothing) if runs/ already holds any run that is not a smoke run (a directory not named
``smoke_*``), if results/hcdf_validation.json is missing, or if results/h5_mode.json already exists (the
preregistration requires a single commit of it; --force overrides only this last check). Otherwise writes results/h5_mode.json with the mode,
the date and the sha256 of hcdf_validation.json. Commit it right away.

results/ is ``jazzloop.guard.RESULTS_DIR`` (the project's, independent of the cwd) and runs/ is its sibling.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

from jazzloop import guard


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["confirmatory", "exploratory"])
    ap.add_argument("--force", action="store_true", help="overwrite an existing results/h5_mode.json")
    a = ap.parse_args(argv)
    results = Path(guard.RESULTS_DIR)
    runs = results.parent / "runs"
    real = sorted(p.name for p in runs.iterdir() if p.is_dir() and not p.name.startswith("smoke_")) \
        if runs.is_dir() else []
    if real:
        print(f"set_h5_mode: runs/ already has non-smoke runs ({', '.join(real[:5])}); the H5 mode must be fixed "
              "before any of them", file=sys.stderr)
        return 1
    val = results / "hcdf_validation.json"
    if not val.is_file():
        print(f"set_h5_mode: {val} is missing; run scripts/validate_hcdf.py first", file=sys.stderr)
        return 1
    dst = results / "h5_mode.json"
    if dst.exists() and not a.force:
        print(f"set_h5_mode: {dst} already exists; the mode is fixed once (use --force to overwrite)", file=sys.stderr)
        return 1
    out = {"mode": a.mode, "date": datetime.now().astimezone().isoformat(timespec="seconds"),
           "hcdf_validation_sha256": hashlib.sha256(val.read_bytes()).hexdigest()}
    dst.write_text(json.dumps(out, indent=2) + "\n")
    print(f"set_h5_mode: {a.mode} -> {results / 'h5_mode.json'}; commit it now")
    return 0


if __name__ == "__main__":
    sys.exit(main())
