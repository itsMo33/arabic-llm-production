#!/usr/bin/env bash
# Creates the training environment in WSL2 (no sudo needed). Heavy files live in ~/allm, not on /mnt/c.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p ~/allm && cd ~/allm
uv venv --python 3.12 --allow-existing train
# torch is pinned to the version vLLM needs, so uv hardlinks one copy into both environments.
VIRTUAL_ENV=~/allm/train uv pip install "torch==2.14.0" unsloth trl peft bitsandbytes datasets rouge-score bert-score matplotlib
