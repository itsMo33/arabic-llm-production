# Arabic LLM: from fine-tuning to production

[SUMMARY]

## The problem

Small open models write fluent Arabic, but their news summaries miss what an editor would lead with. This project fine-tunes Qwen2.5 on Arabic BBC news summaries, serves it behind an API with monitoring, and measures both quality and speed on one consumer GPU (RTX 3070, 8 GB).

## Architecture

```mermaid
flowchart LR
    subgraph Training
        D[Arabic XL-Sum] --> P[Clean and split]
        P --> T[QLoRA with Unsloth]
        T --> A[LoRA adapter]
    end
    subgraph Serving [Docker Compose]
        U[Client or Gradio demo] --> API[FastAPI]
        API --> V[vLLM + GPTQ base model]
        PR[Prometheus] -->|scrapes| API
        PR -->|scrapes| V
        G[Grafana] --> PR
    end
    A --> V
    P -->|500 fixed test articles| E[Evaluation]
    E --> API
```

## Results

### Quality before and after fine-tuning

<!-- improvement -->
<!-- /improvement -->

![Quality](results/charts/quality.png)

Both models run in 4-bit with greedy decoding and the same prompt, so only the adapter differs. "Lead-1" below takes the first sentence of the article.

<!-- quality -->
<!-- /quality -->

[QUALITY_NOTES]

### What ROUGE does not show

<!-- errors -->
<!-- /errors -->

[ERROR_NOTES]

### Training

<!-- training -->
<!-- /training -->

![Loss](results/charts/loss_3b.png)

[TRAINING_NOTES]

### Serving speed

Measured end to end through the API, with a different article in every request.

<!-- benchmarks -->
<!-- /benchmarks -->

![Throughput](results/charts/throughput.png)
![Latency](results/charts/latency_p95.png)

[SERVING_NOTES]

### Quality of the served model

The same 500 articles, sent through the live API:

<!-- live -->
<!-- /live -->

## How to run

You need Windows with WSL2 (or Linux), Docker with GPU access, and an NVIDIA GPU with 8 GB.

```bash
# 1. Environment and data
bash scripts/setup_wsl.sh
python scripts/prepare_data.py

# 2. Base model, then baseline + training + evaluation (resumes after a crash)
hf download unsloth/Qwen2.5-3B-Instruct-bnb-4bit --local-dir ~/allm/models/qwen3b-bnb4
bash scripts/run_experiment.sh 3b --train-rows 12000

# 3. Serve
hf download Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4 --local-dir ~/allm/models/qwen3b-gptq-int4
cp .env.example .env        # set MODELS_DIR and ADAPTER_DIR
docker compose up -d        # official vLLM image
```

If the official vLLM image does not fit on your disk, use the variant that produced the numbers above:

```bash
bash scripts/setup_vllm.sh
docker compose -f docker-compose.yml -f docker-compose.lowdisk.yml up -d
```

Then:

```bash
curl -X POST localhost:8080/summarize -H "Content-Type: application/json" -d '{"text": "..."}'
python demo/app.py                                                   # demo at http://localhost:7860
python benchmarks/load_test.py --label "GPTQ 4-bit" --out results/benchmarks/gptq-int4.json
python scripts/eval_live.py --out results/live_eval_gptq-int4.json   # needs PYTHONPATH=src
```

| Service | Address |
|---|---|
| API docs | http://localhost:8080/docs |
| Grafana dashboard | http://localhost:3000/d/arabic-summarizer |
| Prometheus | http://localhost:9090 |

![Grafana](docs/grafana.png)

## Development

```bash
pip install -e ".[api,dev]"
ruff check . && pytest
```

GitHub Actions runs the same checks. GPU steps are not part of CI.

## Repository

| Path | Content |
|---|---|
| `src/arabic_llm/` | Prompt, data handling and Arabic-aware metrics, shared by every stage |
| `scripts/` | Data preparation, training, evaluation, reports and setup |
| `service/` | FastAPI gateway |
| `benchmarks/` | Load test |
| `monitoring/` | Prometheus and Grafana configuration |
| `results/` | Every raw result, prediction and chart |

[DECISIONS.md](DECISIONS.md) explains the choices, [RESULTS.md](RESULTS.md) lists every number, and [PROGRESS.md](PROGRESS.md) is the work log.

## Limits

- ROUGE compares words with one reference summary. It does not check facts, and a summary can score well and still contain an error.
- The training data is BBC Arabic news. Other styles or dialects were not tested.
- XL-Sum is licensed CC BY-NC-SA 4.0 and Qwen2.5-3B has a non-commercial research licence, so the fine-tuned model is for research and portfolio use only.
