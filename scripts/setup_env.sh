#!/usr/bin/env bash
# Create the conda environment used by FaultLine.
#
# Note on CUDA: this project pins torch to 2.7.1 because that is the newest PyPI
# wheel still built against CUDA 12.6. PyPI's default wheel is CUDA 13, which does
# not run on drivers below 580. Change the pin only after checking `nvidia-smi`.
set -euo pipefail

ENV_NAME="${ENV_NAME:-faultline}"
PYTHON_VER="${PYTHON_VER:-3.11}"
TORCH_VER="${TORCH_VER:-2.7.1}"
TORCHVISION_VER="${TORCHVISION_VER:-0.22.1}"
TORCHAUDIO_VER="${TORCHAUDIO_VER:-2.7.1}"

command -v conda >/dev/null || { echo "conda not found in PATH"; exit 1; }

echo "[1/4] conda env: $ENV_NAME (python $PYTHON_VER)"
if ! conda env list | grep -qE "^${ENV_NAME}\s"; then
  conda create -n "$ENV_NAME" "python=${PYTHON_VER}" -y
fi
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

echo "[2/4] torch ${TORCH_VER} (cu126)"
python -m pip install -U pip setuptools wheel --retries 5 --timeout 120
python -m pip install "torch==${TORCH_VER}" "torchvision==${TORCHVISION_VER}" "torchaudio==${TORCHAUDIO_VER}" \
  --retries 5 --timeout 300

echo "[3/4] faultline (editable) + dev extras"
python -m pip install -e ".[dev]" --retries 5 --timeout 120
python -m pip install transformers accelerate --retries 5 --timeout 120

echo "[4/4] verify"
python - <<'EOF'
import torch, transformers
cuda = torch.version.cuda or "none"
assert cuda.startswith("12."), f"expected CUDA 12.x build, got {cuda}"
print("torch", torch.__version__, "| cuda", cuda, "| available", torch.cuda.is_available())
print("transformers", transformers.__version__)
EOF
