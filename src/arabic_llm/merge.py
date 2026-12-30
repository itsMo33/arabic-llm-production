"""Merge a LoRA adapter into a safetensors checkpoint one tensor at a time.

Peak memory is about one shard, so it works on a machine that cannot hold the
whole model in RAM.
"""

import json
import re
import shutil
from pathlib import Path

PREFIX = "base_model.model."


def load_lora(adapter: Path) -> tuple[dict, float]:
    from safetensors.torch import load_file

    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("use_rslora") or config.get("use_dora") or config.get("bias", "none") != "none":
        raise ValueError("only plain LoRA adapters are supported")
    pairs: dict[str, dict] = {}
    for name, tensor in load_file(adapter / "adapter_model.safetensors").items():
        match = re.fullmatch(r"(.+)\.lora_([AB])(?:\.default)?\.weight", name)
        if not match:
            raise ValueError(f"unexpected adapter tensor {name}")
        pairs.setdefault(match[1].removeprefix(PREFIX) + ".weight", {})[match[2]] = tensor
    return pairs, config["lora_alpha"] / config["r"]


def merge(base: Path, adapter: Path, out: Path, device: str = "cpu") -> int:
    """Write the merged checkpoint and return how many weights were changed."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    pairs, scale = load_lora(adapter)
    out.mkdir(parents=True, exist_ok=True)
    merged = set()
    for shard in sorted(base.glob("*.safetensors")):
        tensors = {}
        with safe_open(shard, framework="pt") as f:
            for name in f.keys():  # noqa: SIM118  (safe_open is not a dict)
                weight = f.get_tensor(name)
                if name in pairs:
                    a = pairs[name]["A"].to(device).float()
                    b = pairs[name]["B"].to(device).float()
                    weight = (weight.to(device).float() + scale * (b @ a)).to(weight.dtype).cpu()
                    merged.add(name)
                tensors[name] = weight.contiguous()
        save_file(tensors, out / shard.name, metadata={"format": "pt"})
    if missing := set(pairs) - merged:
        raise ValueError(f"{len(missing)} adapter weights have no match in the base model, e.g. {sorted(missing)[0]}")
    for file in base.iterdir():
        if file.is_file() and file.suffix in {".json", ".txt", ".jinja"}:
            shutil.copy2(file, out / file.name)
    return len(merged)
