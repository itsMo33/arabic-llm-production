#!/usr/bin/env bash
# Creates the vLLM environment that docker-compose.lowdisk.yml mounts into its container.
# It starts as a hardlinked copy of the training environment, so PyTorch and CUDA are stored once.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/allm
[ -d vllm ] || cp -al train vllm
export VIRTUAL_ENV=~/allm/vllm
uv pip install "vllm==0.36.0"
