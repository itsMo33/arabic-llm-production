"""Run the fixed test set through the live API and write a results JSON."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from arabic_llm.data import read_jsonl
from arabic_llm.metrics import ROUGE_KEYS, mean, rouge_per_example


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preds", type=Path, help="also save the predictions, for scripts/score.py")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--min-rouge-l", type=float, help="exit with an error below this score")
    a = p.parse_args()

    rows = read_jsonl(a.data, a.limit)
    gate = asyncio.Semaphore(a.concurrency)
    failures = []

    async with httpx.AsyncClient(base_url=a.url, timeout=120) as client:

        async def one(row):
            async with gate:
                try:
                    r = await client.post("/summarize", json={"text": row["text"]})
                    r.raise_for_status()
                    return r.json()
                except httpx.HTTPError as e:
                    failures.append({"id": row["id"], "error": repr(e)})
                    return None

        start = time.perf_counter()
        replies = await asyncio.gather(*(one(r) for r in rows))
        seconds = time.perf_counter() - start

    ok = [(row, reply) for row, reply in zip(rows, replies, strict=True) if reply]
    if not ok:
        raise SystemExit(f"every request failed, first error: {failures[0]}")
    scores = rouge_per_example([reply["summary"] for _, reply in ok], [row["summary"] for row, _ in ok])
    result = {
        "rows": len(rows),
        "succeeded": len(ok),
        "failures": failures,
        "seconds": round(seconds, 1),
        "truncated": sum(reply["truncated"] for _, reply in ok),
        "output_tokens_per_s": round(sum(reply["completion_tokens"] for _, reply in ok) / seconds, 1),
        "scores": {k: mean([s[k] for s in scores]) for k in ROUGE_KEYS},
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    if a.preds:
        with open(a.preds, "w", encoding="utf-8", newline="\n") as f:
            for row, reply in ok:
                f.write(json.dumps({"id": row["id"], "prediction": reply["summary"]}, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2))
    if a.min_rouge_l and result["scores"]["rougeL"] < a.min_rouge_l:
        raise SystemExit(f"ROUGE-L {result['scores']['rougeL']:.2f} is below the required {a.min_rouge_l}")


if __name__ == "__main__":
    asyncio.run(main())
