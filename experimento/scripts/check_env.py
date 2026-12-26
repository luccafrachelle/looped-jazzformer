"""Fail fast if the environment does not match the pinned setup. Prints env_info() JSON."""
import json
import os
import shutil
import sys

import jazzloop


def main() -> int:
    info = jazzloop.env_info()
    errors = []
    if info["torch"] != "2.11.0+cu128":
        errors.append(f"torch is {info['torch']}, expected 2.11.0+cu128")
    if info["gpu_capability"] != [12, 0]:
        errors.append(f"CUDA capability is {info['gpu_capability']}, expected [12, 0]")
    if info["miditok"] != "3.1.1":
        errors.append(f"miditok is {info['miditok']}, expected 3.1.1")
    if info["symusic"] != "0.6.0":
        errors.append(f"symusic is {info['symusic']}, expected 0.6.0")
    cc = os.environ.get("CC") or shutil.which("gcc")
    resolved = shutil.which(cc) if cc else None
    if not resolved or not os.access(resolved, os.X_OK):
        errors.append(f"CC {cc!r} does not exist or is not executable")
    print(json.dumps(info, indent=2))
    for e in errors:
        print(f"check_env FAILED: {e}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
