"""Looped transformer for jazz piano."""
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS_CC = ROOT / "tools" / "cc"


def ensure_cc() -> str | None:
    """Make sure a C compiler is available for triton/inductor.

    If CC is already set it is respected. Otherwise, with no gcc on PATH, CC is
    set to the zig-based wrapper tools/cc. Returns the CC in use (None if the
    system gcc is used and CC is unset).
    """
    if os.environ.get("CC"):
        return os.environ["CC"]
    if shutil.which("gcc") is None:
        os.environ["CC"] = str(TOOLS_CC)
    return os.environ.get("CC")


def ensure_alloc_conf() -> str:
    """Default the CUDA allocator to expandable segments (must run before any GPU allocation)."""
    return os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _version(pkg: str) -> str | None:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def git_dirty(root=ROOT) -> list[str] | None:
    """Uncommitted changes that would make a run irreproducible, as ``git status --porcelain`` lines.

    Covers src/ and scripts/ (tracked and untracked files) and configs/ (tracked files only: the generated run
    configs stay untracked until the preregistration commit). None if ``root`` is not a git checkout.
    """
    out = []
    for extra, paths in (([], ["src", "scripts"]), (["--untracked-files=no"], ["configs"])):
        try:
            r = subprocess.run(["git", "status", "--porcelain", *extra, "--", *paths], cwd=root,
                               capture_output=True, text=True, check=True)
        except (subprocess.CalledProcessError, OSError):
            return None
        out += [ln for ln in r.stdout.splitlines() if ln.strip()]
    return out


def env_info() -> dict:
    """Snapshot of the environment, stored in each run's config.yaml."""
    import torch

    cuda = torch.cuda.is_available()
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        git = None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": _version("triton"),
        "miditok": _version("miditok"),
        "symusic": _version("symusic"),
        "gpu_name": torch.cuda.get_device_name() if cuda else None,
        "gpu_capability": list(torch.cuda.get_device_capability()) if cuda else None,
        "driver": _driver_version() if cuda else None,
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "CC": os.environ.get("CC"),
        "git": git,
        "git_dirty": None if (dirty := git_dirty()) is None else bool(dirty),
    }


def _driver_version() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        return out.splitlines()[0].strip()
    except (subprocess.CalledProcessError, OSError, IndexError):
        return None


ensure_alloc_conf()
ensure_cc()
