"""Draw every chart from the saved result files. A chart is skipped if its data is missing."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"
CHARTS = RESULTS / "charts"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
    }
)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def save(fig, name: str) -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(CHARTS / name, dpi=160)
    plt.close(fig)
    print("wrote", name)


def loss_chart(size: str) -> None:
    log = load_log(RESULTS / f"train_{size}_log.jsonl")
    train = {r["step"]: r["loss"] for r in log if "loss" in r}
    val = {r["step"]: r["eval_loss"] for r in log if "eval_loss" in r}
    if not train:
        return
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(train.keys(), train.values(), color=BLUE, lw=1.6, label="training")
    if val:
        ax.plot(val.keys(), val.values(), color=ORANGE, lw=2, marker="o", ms=6, mec="white", label="validation")
        step, value = list(val.items())[-1]
        ax.annotate(f"{value:.3f}", (step, value), xytext=(0, -17), textcoords="offset points", ha="right")
    ax.set(title=f"Qwen2.5-{size.upper()} QLoRA loss", xlabel="optimizer step", ylabel="cross-entropy loss")
    ax.legend(frameon=False)
    save(fig, f"loss_{size}.png")


def memory_chart(size: str) -> None:
    log = [r for r in load_log(RESULTS / f"train_{size}_log.jsonl") if "loss" in r]
    if not log:
        return
    fig, ax = plt.subplots(figsize=(8, 3.6))
    steps = [r["step"] for r in log]
    ax.plot(steps, [r["device_used_gb"] for r in log], color=BLUE, lw=2, label="whole GPU, desktop apps included")
    ax.plot(steps, [r["torch_peak_reserved_gb"] for r in log], color=ORANGE, lw=2, label="training process, peak")
    ax.set(title=f"Qwen2.5-{size.upper()} GPU memory", xlabel="optimizer step", ylabel="GB", ylim=(0, 9.4))
    ax.legend(frameon=False, loc="lower right")
    save(fig, f"memory_{size}.png")


def quality_chart() -> None:
    report = load(RESULTS / "scores.json")
    if not report:
        return
    names = [n for n in report["scores"] if n != "lead-1"][:4]
    colors = dict(zip(names, (BLUE, ORANGE, AQUA, "#f2a600"), strict=False))
    metrics = {"rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeL": "ROUGE-L", "bertscore_f1": "BERTScore F1"}
    fig, ax = plt.subplots(figsize=(9, 4.6))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        xs = [m + (i - (len(names) - 1) / 2) * width for m in range(len(metrics))]
        values = [report["scores"][name][k] for k in metrics]
        ax.bar(xs, values, width * 0.92, color=colors[name], label=name)
        for x, v in zip(xs, values, strict=True):
            ax.annotate(f"{v:.1f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(range(len(metrics)), list(metrics.values()))
    ax.set(title=f"Test-set quality ({report['test_rows']} articles)", ylabel="score (0-100)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "quality.png")


def benchmark_charts() -> None:
    runs = [load(p) for p in sorted((RESULTS / "benchmarks").glob("*.json"))][:3]
    if not runs:
        return
    colors = (BLUE, ORANGE, AQUA)
    charts = (
        ("output_tokens_per_s", "Output tokens per second", "tokens/s", "throughput.png"),
        ("latency_p95_s", "p95 latency", "seconds", "latency_p95.png"),
    )
    for key, title, unit, name in charts:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        top = max(r[key] for run in runs for r in run["levels"])
        labelled = []
        for run, color in zip(runs, colors, strict=False):
            xs = [r["concurrency"] for r in run["levels"]]
            ys = [r[key] for r in run["levels"]]
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=7, mec="white", label=run["label"])
            if any(abs(ys[-1] - y) < top * 0.04 for y in labelled):
                continue  # the label would overlap; RESULTS.md has every value
            labelled.append(ys[-1])
            ax.annotate(
                f"{ys[-1]:.0f}" if ys[-1] >= 100 else f"{ys[-1]:.1f}",
                (xs[-1], ys[-1]),
                xytext=(8, -4),
                textcoords="offset points",
            )
        ax.set(title=title, xlabel="concurrent requests", ylabel=unit, ylim=(0, None))
        ax.set_xticks([r["concurrency"] for r in runs[0]["levels"]])
        ax.legend(frameon=False)
        save(fig, name)


if __name__ == "__main__":
    for model_size in ("3b", "7b"):
        loss_chart(model_size)
        memory_chart(model_size)
    quality_chart()
    benchmark_charts()
