"""Download one raw data source into data/raw/<source>/ and record it in data/raw/MANIFEST.json.

usage: download.py --source pijama|jtd|aria [--root data/raw] [--pijama-commit SHA]

Ask the user before every run: each source is a separate, explicitly approved download (PLAN §10, Fase 1).
- pijama: midi_kong.zip and midi_hawthorne.zip from Zenodo record 8354955 (md5 from the Zenodo API), plus
  pijama.csv from github.com/almostimplemented/PiJAMA pinned to a commit (no published checksum: sha256 recorded).
- jtd: jazz-trio-database-v02.zip from the GitHub release v02 (size, and sha256 when the API publishes a digest).
- aria: aria-midi-v1-pruned-ext.tar.gz from the HF dataset loubb/aria-midi with ``hf_hub_download`` (resumable),
  into local_dir=data/raw/aria (no cache outside the project); size and LFS sha256 from the HF API.
Downloaded files are untrusted data: nothing in them is executed or extracted here.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

# P2: no HF cache (metadata, xet chunks) outside the project; must be set before importing huggingface_hub.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "data" / "raw" / ".hf_home"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

from jazzloop.corpus import ensure_free_space  # noqa: E402

ZENODO_RECORD = "8354955"
ZENODO_API = "https://zenodo.org/api/records/{record}"
PIJAMA_FILES = ["midi_kong.zip", "midi_hawthorne.zip"]
PIJAMA_REPO = "almostimplemented/PiJAMA"
PIJAMA_CSV = "pijama.csv"
JTD_REPO = "HuwCheston/Jazz-Trio-Database"
JTD_TAG = "v02"
JTD_FILE = "jazz-trio-database-v02.zip"
ARIA_REPO = "loubb/aria-midi"
ARIA_FILE = "aria-midi-v1-pruned-ext.tar.gz"
USER_AGENT = "jazzloop-download/0.1"
CHUNK = 1 << 20


def _request(url, headers=None):
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})


def get_json(url):
    with urllib.request.urlopen(_request(url, {"Accept": "application/json"}), timeout=60) as r:
        return json.load(r)


def fetch(url, dest: Path, expected_size=None) -> None:
    """Stream ``url`` to ``dest`` through ``dest.part``, resuming a partial file with an HTTP Range request.

    A .part that is already complete (or longer than the file) makes the server answer 416 to the Range request:
    the .part is finalized if ``expected_size`` is known and matches (the caller then checks its hash), otherwise
    it is deleted and the download restarts from scratch.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    try:
        with urllib.request.urlopen(_request(url, headers), timeout=300) as r:
            mode = "ab" if have and r.status == 206 else "wb"
            with open(part, mode) as f:
                while chunk := r.read(CHUNK):
                    f.write(chunk)
    except urllib.error.HTTPError as e:
        if e.code != 416 or not have:
            raise
        if expected_size is None or have != expected_size:
            print(f"{dest.name}: {have}-byte .part not resumable (HTTP 416); restarting", flush=True)
            part.unlink()
            return fetch(url, dest, expected_size)
    if expected_size is not None and part.stat().st_size != expected_size:
        raise SystemExit(f"{dest.name}: got {part.stat().st_size} bytes, expected {expected_size}")
    part.replace(dest)


def file_hash(path, algo="md5") -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected: str, algo: str = "md5") -> bool:
    """True iff the ``algo`` digest of ``path`` equals ``expected`` (hex, case-insensitive)."""
    return file_hash(path, algo) == expected.strip().lower()


def record(manifest, key: str, entry: dict) -> None:
    """Insert or replace ``key`` (path relative to the raw root) in MANIFEST.json."""
    manifest = Path(manifest)
    m = json.loads(manifest.read_text()) if manifest.exists() else {}
    m[key] = {**entry, "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")


def _get_verified(root: Path, source: str, name: str, url: str, size, expected, algo) -> dict:
    """Download unless already present and valid; verify; delete and abort on mismatch."""
    dest = root / source / name
    if not (dest.exists() and expected and verify(dest, expected, algo)):
        fetch(url, dest, size)
    entry = dict(source=source, url=url, size=dest.stat().st_size, sha256=file_hash(dest, "sha256"))
    if expected:
        ok = verify(dest, expected, algo)
        entry.update({algo: expected.lower(), "verified": ok})
        if not ok:
            dest.unlink()
            raise SystemExit(f"{source}/{name}: {algo} mismatch (expected {expected}); file removed")
    else:
        entry.update(verified=None, note="no published checksum; sha256 recorded")
    record(root / "MANIFEST.json", f"{source}/{name}", entry)
    return entry


def download_zenodo(root, source: str, record_id: str, names) -> None:
    root = Path(root)
    files = {f["key"]: f for f in get_json(ZENODO_API.format(record=record_id))["files"]}
    for name in names:
        f = files[name]
        algo, digest = f["checksum"].split(":", 1)
        _get_verified(root, source, name, f["links"]["self"], f["size"], digest, algo)


def download_pijama_csv(root, commit=None) -> None:
    root = Path(root)
    # HEAD = the tip of the default branch, whatever it is called
    commit = commit or get_json(f"https://api.github.com/repos/{PIJAMA_REPO}/commits/HEAD")["sha"]
    url = f"https://raw.githubusercontent.com/{PIJAMA_REPO}/{commit}/{PIJAMA_CSV}"
    entry = _get_verified(root, "pijama", PIJAMA_CSV, url, None, None, None)
    record(root / "MANIFEST.json", f"pijama/{PIJAMA_CSV}", {**entry, "commit": commit})


def download_jtd(root) -> None:
    root = Path(root)
    rel = get_json(f"https://api.github.com/repos/{JTD_REPO}/releases/tags/{JTD_TAG}")
    a = next(x for x in rel["assets"] if x["name"] == JTD_FILE)
    digest = a.get("digest") or ""
    expected = digest.split(":", 1)[1] if digest.startswith("sha256:") else None
    _get_verified(root, "jtd", JTD_FILE, a["browser_download_url"], a["size"], expected, "sha256")


def hf_file_meta(repo: str, filename: str):
    """(size in bytes, LFS sha256) of a file in a HF dataset repo."""
    info = HfApi().get_paths_info(repo, [filename], repo_type="dataset", expand=True)[0]
    lfs = info.lfs
    sha = lfs["sha256"] if isinstance(lfs, dict) else lfs.sha256
    return int(info.size), sha


def download_aria(root, min_free_gb: float = 10.0) -> None:
    root = Path(root)
    size, sha = hf_file_meta(ARIA_REPO, ARIA_FILE)
    local = root / "aria"
    local.mkdir(parents=True, exist_ok=True)
    ensure_free_space(local, min_free_gb, need_bytes=size)
    path = Path(hf_hub_download(repo_id=ARIA_REPO, filename=ARIA_FILE, repo_type="dataset", local_dir=str(local)))
    entry = dict(source="aria", url=f"hf://datasets/{ARIA_REPO}/{ARIA_FILE}", size=path.stat().st_size,
                 sha256=sha, verified=path.stat().st_size == size and verify(path, sha, "sha256"))
    if not entry["verified"]:
        path.unlink()
        raise SystemExit(f"aria/{ARIA_FILE}: size or sha256 mismatch; file removed")
    record(root / "MANIFEST.json", f"aria/{ARIA_FILE}", entry)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["pijama", "jtd", "aria"])
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--pijama-commit", help="PiJAMA repo commit for pijama.csv "
                    "(default: the default branch's HEAD; recorded in MANIFEST.json)")
    a = ap.parse_args(argv)
    if a.source == "pijama":
        download_zenodo(a.root, "pijama", ZENODO_RECORD, PIJAMA_FILES)
        download_pijama_csv(a.root, a.pijama_commit)
    elif a.source == "jtd":
        download_jtd(a.root)
    else:
        download_aria(a.root)
    print(f"{a.source}: done; see {Path(a.root) / 'MANIFEST.json'}")


if __name__ == "__main__":
    main()
