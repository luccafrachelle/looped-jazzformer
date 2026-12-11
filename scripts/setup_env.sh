#!/usr/bin/env bash
# Layered venv: project packages on top of the shared main venv (torch etc.).
set -euo pipefail
cd "$(dirname "$0")/.."
/usr/bin/python3.12 -m venv .venv
echo "/home/lfrachelle/.venvs/main/lib/python3.12/site-packages" \
    > .venv/lib/python3.12/site-packages/zz_main_venv.pth
.venv/bin/pip install miditok==3.1.1 symusic==0.6.0 ziglang==0.17.1 choix==0.5.0 \
    statsmodels pyloudnorm pyyaml pytest tqdm
.venv/bin/python -c "import matplotlib" 2>/dev/null || .venv/bin/pip install matplotlib
# pytest is already in the main venv; force a local copy so .venv/bin/pytest exists.
.venv/bin/pip install --ignore-installed pytest
.venv/bin/pip install -e .
# Freeze only this venv's own packages; record torch/triton/CUDA resolved from the main venv.
{
    .venv/bin/python -c "import torch, importlib.metadata as m; print(f'# torch=={torch.__version__} (from ~/.venvs/main)'); print(f'# triton=={m.version(\"triton\")} (from ~/.venvs/main)'); print(f'# cuda=={torch.version.cuda} (from ~/.venvs/main)')"
    .venv/bin/pip freeze --path .venv/lib/python3.12/site-packages --exclude-editable
} > requirements.lock
