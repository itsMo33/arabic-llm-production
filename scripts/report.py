"""Build RESULTS.md and the result tables in README.md from the saved result files."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"
METRICS = {"rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeL": "ROUGE-L", "bertscore_f1": "BERTScore F1"}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)


def quality() -> str:
    r = load(RESULTS / "scores.json")
    rows = [[name, *(f"{m[k]:.2f}" for k in METRICS), f"{m['words']:.1f}"] for name, m in r["scores"].items()]
    note = f"\n\n{r['test_rows']} fixed test articles. Reference summaries average {r['reference_words']:.1f} words."
    return table(["System", *METRICS.values(), "Words"], rows) + note


def improvement() -> str:
    r = load(RESULTS / "scores.json")
    rows = []
    for name, base in r["pairs"].items():
        for k, label in METRICS.items():
            before, after, d = r["scores"][base][k], r["scores"][name][k], r["comparisons"][name][k]
            rows.append(
                [
                    name,
                    label,
                    f"{before:.2f}",
                    f"{after:.2f}",
                    f"{d['relative_pct']:+.1f}%",
                    f"{d['mean_diff']:+.2f} [{d['ci95_low']:+.2f}, {d['ci95_high']:+.2f}]",
                ]
            )
    return table(["Model", "Metric", "Before", "After", "Change", "Difference, points [95% CI]"], rows)


def training() -> str:
    rows = []
    for size in ("3b", "7b"):
        s = load(RESULTS / f"train_{size}_summary.json")
        if not s:
            continue
        log = [json.loads(x) for x in (RESULTS / f"train_{size}_log.jsonl").read_text().splitlines()]
        evals = [(x["step"], x["eval_loss"]) for x in log if "eval_loss" in x]
        m = s["metrics"]
        hours = m["train_runtime"] / 3600
        speed = m["train_samples_per_second"]
        rows.append(
            [
                f"Qwen2.5-{size.upper()}",
                str(s["args"]["train_rows"]),
                str(s["steps"]),
                f"{hours:.2f}",
                f"{speed:.2f}",
                f"{s['torch_peak_reserved_gb']:.2f}",
                f"{evals[0][1]:.3f} (step {evals[0][0]}) -> {s['final_eval_loss']:.3f}",
            ]
        )
    header = ["Model", "Articles", "Steps", "Hours", "Samples/s", "Peak VRAM (GB)", "Validation loss"]
    return table(header, rows)


def benchmarks() -> str:
    rows = []
    for path in sorted((RESULTS / "benchmarks").glob("*.json")):
        run = load(path)
        for x in run["levels"]:
            rows.append(
                [
                    run["label"],
                    str(x["concurrency"]),
                    f"{x['requests_per_s']:.2f}",
                    f"{x['output_tokens_per_s']:.0f}",
                    f"{x['total_tokens_per_s']:.0f}",
                    f"{x['latency_p50_s']:.2f}",
                    f"{x['latency_p95_s']:.2f}",
                    f"{x['requests']}",
                    str(x["errors"]),
                ]
            )
    vram = []
    for path in sorted((RESULTS / "benchmarks").glob("*.json")):
        run = load(path)
        vram.append(f"{run['label']}: {max(x['gpu_used_mb'] for x in run['levels']) / 1024:.1f} GB")
    header = ["Model", "Concurrent", "Req/s", "Output tok/s", "Total tok/s", "p50 (s)", "p95 (s)", "Requests", "Errors"]
    note = "\n\nGPU memory in use during the test, desktop apps included: "
    return table(header, rows) + note + ", ".join(vram) + "."


def live() -> str:
    rows = []
    for path in sorted(RESULTS.glob("live_eval*.json")):
        r = load(path)
        s = r["scores"]
        rows.append(
            [
                path.stem.removeprefix("live_eval_"),
                f"{r['succeeded']}/{r['rows']}",
                *(f"{s[k]:.2f}" for k in ("rouge1", "rouge2", "rougeL")),
                f"{r['seconds']:.0f}",
            ]
        )
    return table(["Served model", "Succeeded", "ROUGE-1", "ROUGE-2", "ROUGE-L", "Seconds"], rows)


def errors() -> str:
    rows = []
    for name, r in load(RESULTS / "error_analysis.json").items():
        share = r["with_unsupported_number"] / r["with_numbers"] * 100
        rows.append(
            [
                name,
                f"{r['with_unsupported_number']} of {r['with_numbers']} ({share:.0f}%)",
                f"{r['foreign_script']} of {r['rows']}",
                f"{r['unfinished']} of {r['rows']}",
            ]
        )
    header = [
        "Summaries",
        "Number not in the article*",
        "Chinese or Japanese characters",
        "Unfinished sentence",
    ]
    note = "\n\n\\* Counted among the summaries that contain digits. Numbers written as words are not matched."
    return table(header, rows) + note


SECTIONS = {
    "errors": errors,
    "quality": quality,
    "improvement": improvement,
    "training": training,
    "benchmarks": benchmarks,
    "live": live,
}


def fill(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for name, build in SECTIONS.items():
        pattern = re.compile(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", re.S)
        if pattern.search(text):
            body = build()
            text = pattern.sub(lambda m, body=body: f"{m[1]}{body}\n{m[2]}", text)
    path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    for name in ("README.md", "RESULTS.md"):
        fill(ROOT / name)
        print("updated", name)
