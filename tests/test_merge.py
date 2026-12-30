import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

from arabic_llm.merge import merge  # noqa: E402


def make_checkpoint(tmp_path, lora_target):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    weights = {"model.q_proj.weight": torch.ones(4, 3), "model.norm.weight": torch.ones(3)}
    save_file(weights, base / "model.safetensors")
    (base / "config.json").write_text("{}")
    lora = {
        f"base_model.model.{lora_target}.lora_A.weight": torch.ones(2, 3),
        f"base_model.model.{lora_target}.lora_B.weight": torch.ones(4, 2),
    }
    save_file(lora, adapter / "adapter_model.safetensors")
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}))
    return base, adapter


def test_merge_adds_the_scaled_delta(tmp_path):
    base, adapter = make_checkpoint(tmp_path, "model.q_proj")
    assert merge(base, adapter, tmp_path / "out") == 1
    out = load_file(tmp_path / "out/model.safetensors")
    # 1 + (alpha / r) * (B @ A) = 1 + 2 * 2
    assert torch.equal(out["model.q_proj.weight"], torch.full((4, 3), 5.0))
    assert torch.equal(out["model.norm.weight"], torch.ones(3))
    assert (tmp_path / "out/config.json").exists()


def test_unmatched_adapter_weight_is_an_error(tmp_path):
    base, adapter = make_checkpoint(tmp_path, "model.other_proj")
    with pytest.raises(ValueError, match="no match"):
        merge(base, adapter, tmp_path / "out")
