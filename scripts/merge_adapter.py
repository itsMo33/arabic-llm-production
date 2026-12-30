"""Merge the trained adapter into the full-precision base model."""

import argparse
from pathlib import Path

from arabic_llm.merge import merge

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    print("merged weights:", merge(a.base, a.adapter, a.out, a.device))
