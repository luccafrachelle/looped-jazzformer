"""Test-split guard: the test splits stay closed until the preregistration is written and hashed."""
import hashlib
from pathlib import Path

TEST_SPLITS = frozenset({"test", "test_title_disjoint", "aria_test", "jtd_eval"})


def _prereg_ok(results_dir: Path) -> bool:
    md, sha = results_dir / "prereg.md", results_dir / "prereg.sha256"
    if not md.is_file() or not sha.is_file():
        return False
    tokens = sha.read_text().split()  # sha256sum format: "<hex>  prereg.md"
    if not tokens:
        return False
    return hashlib.sha256(md.read_bytes()).hexdigest() == tokens[0].lower()


def check_test_access(split: str, results_dir="results") -> None:
    """Raise PermissionError for a test split unless results/prereg.md matches results/prereg.sha256."""
    if split in TEST_SPLITS and not _prereg_ok(Path(results_dir)):
        raise PermissionError(f"{split} bloqueado hasta el preregistro (results/prereg.md)")
