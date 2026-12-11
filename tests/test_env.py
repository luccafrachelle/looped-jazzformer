import os
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import jazzloop

ROOT = Path(__file__).resolve().parents[1]


def test_torch_pinned():
    assert torch.__version__ == "2.11.0+cu128"


@pytest.mark.gpu
def test_cuda_capability():
    assert torch.cuda.get_device_capability() == (12, 0)


def test_pins():
    assert version("miditok") == "3.1.1" and version("symusic") == "0.6.0"


def test_ensure_cc_without_gcc(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.delenv("CC", raising=False)
    assert jazzloop.ensure_cc().endswith("tools/cc") and os.environ["CC"].endswith("tools/cc")


def test_alloc_conf_default(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    assert jazzloop.ensure_alloc_conf() == "expandable_segments:True"


def test_check_env_fails_without_cc(tmp_path):
    env = dict(os.environ, CC=str(tmp_path / "missing-cc"))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_env.py")],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 1
    assert "check_env FAILED: CC" in r.stderr


@pytest.mark.gpu
def test_compile_smoke():
    f = torch.compile(lambda x: F.gelu(x) * 2)
    x = torch.randn(256, device="cuda")
    assert torch.allclose(f(x), F.gelu(x) * 2, atol=1e-5)
