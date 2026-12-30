"""Quantize the merged model for vLLM with GPTQ, calibrated on training articles."""

import argparse
from pathlib import Path

from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

from arabic_llm.data import read_jsonl, training_example


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--scheme", choices=["W4A16", "W8A8"], required=True)
    p.add_argument("--data", type=Path, default=Path("data/train.jsonl"))
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype="auto")
    rows = []
    for r in read_jsonl(a.data, a.samples):
        ids = training_example(tokenizer, r)["input_ids"]
        rows.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
    oneshot(
        model=model,
        dataset=Dataset.from_list(rows),
        recipe=GPTQModifier(targets="Linear", scheme=a.scheme, ignore=["lm_head"]),
        max_seq_length=1536,
        num_calibration_samples=len(rows),
    )
    model.save_pretrained(a.out, save_compressed=True)
    tokenizer.save_pretrained(a.out)


if __name__ == "__main__":
    main()
