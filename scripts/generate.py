"""Generate test-set summaries with a 4-bit model, with or without a LoRA adapter.

Greedy decoding and identical settings for every model. Finished rows are kept,
so an interrupted run continues where it stopped.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # no optional kernels downloaded from the Hub

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from arabic_llm.data import MAX_NEW_TOKENS, prompt_text, read_jsonl


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter")
    p.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)

    # Fail or shrink the pool instead of spilling into system memory, which grows the Windows pagefile.
    torch.cuda.set_per_process_memory_fraction(0.85)
    tokenizer = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, device_map={"": 0}, dtype=torch.bfloat16)
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    done = {r["id"] for r in read_jsonl(a.out)} if a.out.exists() else set()
    rows = [r for r in read_jsonl(a.data, a.limit) if r["id"] not in done]
    rows.sort(key=lambda r: len(r["text"]))
    tokens = 0
    start = time.time()
    for i in range(0, len(rows), a.batch):
        chunk = rows[i : i + a.batch]
        texts = [prompt_text(tokenizer, r["text"]) for r in chunk]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
            )
        new = out[:, enc["input_ids"].shape[1] :]
        tokens += int((new != tokenizer.pad_token_id).sum())
        with open(a.out, "a", encoding="utf-8") as f:
            for r, ids in zip(chunk, new, strict=True):
                text = tokenizer.decode(ids, skip_special_tokens=True).strip()
                f.write(json.dumps({"id": r["id"], "prediction": text}, ensure_ascii=False) + "\n")
        torch.cuda.empty_cache()  # batch shapes vary a lot; without this the memory pool outgrows 8 GB
        print(f"{i + len(chunk)}/{len(rows)} {time.time() - start:.0f}s", flush=True)
    seconds = time.time() - start
    peak = torch.cuda.max_memory_reserved() / 1e9
    print(
        json.dumps(
            {"rows": len(rows), "seconds": seconds, "tokens_per_s": tokens / max(seconds, 1e-9), "peak_gb": peak}
        )
    )


if __name__ == "__main__":
    main()
