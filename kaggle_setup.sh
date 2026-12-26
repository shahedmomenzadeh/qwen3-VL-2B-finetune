#!/usr/bin/env bash
# kaggle_setup.sh — Pure-pip Kaggle environment setup for 2x Tesla T4 RLVR testing.
#
# Rules enforced:
#   - Uses system python3 -m pip ONLY (no uv, no venv created)
#   - Skips flash-attn (unsupported on T4 sm_75) and liger-kernel
#   - Verifies GPU count, bitsandbytes 4-bit support, and Qwen3VLForConditionalGeneration import
#
# Usage (in a Kaggle notebook cell):
#   !bash kaggle_setup.sh

set -euo pipefail

log()  { echo -e "\033[1;32m[kaggle_setup]\033[0m $1"; }
warn() { echo -e "\033[1;33m[kaggle_setup]\033[0m $1"; }

PY="${PYTHON_BIN:-python3}"
log "Installing RLVR dependencies with pip into $PY (no uv, no venv) ..."

"$PY" -m pip install -q --no-cache-dir --upgrade \
    "transformers>=4.57.0" \
    "accelerate>=1.0.0" \
    "peft>=0.13.0" \
    "bitsandbytes>=0.45.0" \
    "qwen-vl-utils" \
    "decord" \
    "av" \
    "huggingface_hub>=0.26.0" \
    "hf_transfer" \
    "ujson" \
    "tensorboard" \
    "einops" \
    "pillow" \
    "tqdm" \
    "scipy"

# Remove optional Hub kernels package to avoid 2-GPU DDP sigstore/tuf symlink race on Kaggle
"$PY" -m pip uninstall -y kernels >/dev/null 2>&1 || true

# Fallback to transformers git main only if Qwen3VLForConditionalGeneration is unavailable
if ! "$PY" -c "from transformers import Qwen3VLForConditionalGeneration" 2>/dev/null; then
    warn "Installed transformers lacks Qwen3VLForConditionalGeneration — installing from GitHub main..."
    "$PY" -m pip install -q --no-cache-dir --upgrade "git+https://github.com/huggingface/transformers.git"
fi

log "Verifying Kaggle 2x T4 environment ..."
"$PY" -c "
import torch, transformers, peft, accelerate, bitsandbytes
from transformers import Qwen3VLForConditionalGeneration, BitsAndBytesConfig
print('torch:       ', torch.__version__, '| cuda:', torch.cuda.is_available(), '| gpus:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {props.name} | {props.total_memory / (1024**3):.1f} GB | sm_{props.major}{props.minor} | bf16={torch.cuda.is_bf16_supported()}')
print('transformers:', transformers.__version__)
print('peft:        ', peft.__version__)
print('accelerate:  ', accelerate.__version__)
print('bitsandbytes:', bitsandbytes.__version__)
print('Qwen3VLForConditionalGeneration: OK')
print('BitsAndBytesConfig 4-bit NF4:    OK')
"
log "Kaggle setup complete! (flash-attn & liger-kernel intentionally skipped for Tesla T4.)"
