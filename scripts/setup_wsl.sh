#!/usr/bin/env bash
# Creates the training environment in WSL2 (no sudo needed). Heavy files live in ~/allm, not on /mnt/c.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
repo="$(cd "$(dirname "$0")/.." && pwd)"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p ~/allm && cd ~/allm
uv venv --python 3.12 --allow-existing train
export VIRTUAL_ENV=~/allm/train
# torch is pinned to the version vLLM needs, so uv hardlinks one copy into both environments.
printf '%s\n' "torch==2.14.0" unsloth trl peft bitsandbytes datasets rouge-score bert-score matplotlib > train.in
uv pip compile -q --python-version 3.12 train.in -o train.lock
train/bin/python "$repo/scripts/fetch_wheels.py" train.lock wheels
uv pip install --find-links wheels -r train.lock
rm -rf wheels
