"""Closed-loop load test of the live API at several concurrency levels.

Every level sends different test articles, so vLLM's prefix cache cannot reuse
work across requests beyond the shared system prompt. Each level runs for a
fixed time after a short warm-up.
"""

import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path

import httpx


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def gpu_used_mb() -> int | None:
    try:
        cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        return int(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


async def run_level(client, texts, concurrency: int, seconds: float) -> dict:
    latencies, errors = [], 0
    prompt_tokens = completion_tokens = 0
    start = time.perf_counter()
    deadline = start + seconds

    async def worker():
        nonlocal errors, prompt_tokens, completion_tokens
        while time.perf_counter() < deadline:
            text = next(texts)
            t0 = time.perf_counter()
            try:
                r = await client.post("/summarize", json={"text": text})
                r.raise_for_status()
                body = r.json()
            except (httpx.HTTPError, ValueError):
                errors += 1
                continue
            latencies.append(time.perf_counter() - t0)
            prompt_tokens += body["prompt_tokens"]
            completion_tokens += body["completion_tokens"]

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - start
    if not latencies:
        raise SystemExit(f"no request succeeded at concurrency {concurrency} ({errors} errors)")
    return {
        "concurrency": concurrency,
        "requests": len(latencies),
        "errors": errors,
        "wall_s": round(wall, 2),
        "requests_per_s": round(len(latencies) / wall, 3),
        "output_tokens_per_s": round(completion_tokens / wall, 1),
        "total_tokens_per_s": round((prompt_tokens + completion_tokens) / wall, 1),
        "latency_p50_s": round(percentile(latencies, 0.50), 3),
        "latency_p95_s": round(percentile(latencies, 0.95), 3),
        "latency_mean_s": round(sum(latencies) / len(latencies), 3),
        "gpu_used_mb": gpu_used_mb(),
    }


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--data", type=Path, default=Path("data/train.jsonl"))
    p.add_argument("--offset", type=int, default=30000, help="first row to use; keep it past the training rows")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 5, 10, 20])
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--label", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    with open(a.data, encoding="utf-8") as f:
        rows = [json.loads(line)["text"] for i, line in enumerate(f) if i >= a.offset]
    texts = iter(rows)
    results = []
    async with httpx.AsyncClient(base_url=a.url, timeout=120) as client:
        await run_level(client, texts, 4, 5)  # warm-up, not reported
        for level in a.concurrency:
            results.append(await run_level(client, texts, level, a.seconds))
            print(json.dumps(results[-1]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"label": a.label, "levels": results}, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
