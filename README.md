# Arabic LLM: from fine-tuning to production

Fine-tuning Qwen2.5 to summarize Arabic news, then serving it with an API, monitoring and load tests, all on one RTX 3070 with 8 GB.

- **Quality:** fine-tuning raised ROUGE-L from 13.8 to 23.0 for the 3B model (+67%) and from 15.0 to 25.9 for the 7B model (+72%), on 500 held-out articles.
- **Training cost:** 53 minutes for 3B and 3.75 hours for 7B, using at most 5.8 GB of GPU memory.
- **Speed:** the 3B model serves 20 requests at once at 281 output tokens/s with no errors, and answers a single request in 0.55 s (median).
- **Main weakness:** the fine-tuned models more often state numbers that are not in the article. See [What ROUGE does not show](#what-rouge-does-not-show).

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
| Model | Metric | Before | After | Change | Difference, points [95% CI] |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-3B + QLoRA | ROUGE-1 | 16.15 | 27.05 | +67.5% | +10.90 [+9.66, +12.15] |
| Qwen2.5-3B + QLoRA | ROUGE-2 | 3.88 | 11.30 | +191.0% | +7.42 [+6.37, +8.45] |
| Qwen2.5-3B + QLoRA | ROUGE-L | 13.76 | 23.04 | +67.4% | +9.28 [+8.07, +10.46] |
| Qwen2.5-3B + QLoRA | BERTScore F1 | 70.40 | 75.33 | +7.0% | +4.93 [+4.51, +5.36] |
| Qwen2.5-7B + QLoRA | ROUGE-1 | 18.37 | 30.31 | +65.0% | +11.94 [+10.70, +13.13] |
| Qwen2.5-7B + QLoRA | ROUGE-2 | 4.84 | 13.48 | +178.4% | +8.64 [+7.64, +9.68] |
| Qwen2.5-7B + QLoRA | ROUGE-L | 15.00 | 25.85 | +72.3% | +10.85 [+9.71, +11.99] |
| Qwen2.5-7B + QLoRA | BERTScore F1 | 71.41 | 76.40 | +7.0% | +4.99 [+4.57, +5.43] |
<!-- /improvement -->

![Quality](results/charts/quality.png)

Before and after use the same 4-bit model, prompt and greedy decoding, so only the adapter differs. "Lead-1" below takes the first sentence of the article.

<!-- quality -->
| System | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | Words |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-3B base | 16.15 | 3.88 | 13.76 | 70.40 | 14.9 |
| Qwen2.5-3B + QLoRA | 27.05 | 11.30 | 23.04 | 75.33 | 20.8 |
| Qwen2.5-7B base | 18.37 | 4.84 | 15.00 | 71.41 | 22.9 |
| Qwen2.5-7B + QLoRA | 30.31 | 13.48 | 25.85 | 76.40 | 20.8 |
| lead-1 | 15.92 | 4.17 | 12.60 | 70.17 | 29.0 |

500 fixed test articles. Reference summaries average 23.7 words.
<!-- /quality -->

- The base models score only slightly better than copying the first sentence of the article. The fine-tuned models are clearly better than both.
- 7B is about 12% better than 3B on ROUGE-1 and ROUGE-L after fine-tuning. The 3B model after fine-tuning beats the 7B model before it.

### What ROUGE does not show

<!-- errors -->
| Summaries | Number not in the article* | Chinese or Japanese characters | Unfinished sentence |
| --- | --- | --- | --- |
| Reference summaries | 78 of 116 (67%) | 0 of 500 | 2 of 500 |
| Qwen2.5-3B base | 16 of 106 (15%) | 55 of 500 | 185 of 500 |
| Qwen2.5-3B + QLoRA | 75 of 134 (56%) | 2 of 500 | 6 of 500 |
| Qwen2.5-7B base | 30 of 153 (20%) | 23 of 500 | 20 of 500 |
| Qwen2.5-7B + QLoRA | 80 of 146 (55%) | 1 of 500 | 2 of 500 |

\* Counted among the summaries that contain digits. Numbers written as words are not matched.
<!-- /errors -->

Fine-tuning fixed two visible problems: Chinese characters inside Arabic text and unfinished sentences.

It also added a risk. More than half of the fine-tuned summaries that contain digits have a number that the article does not. The likely cause is the data: the human reference summaries do the same even more often, because they can include facts that the article body leaves out. ROUGE does not penalize it much. The problem is not limited to numbers: for the example article in the demo, the 3B model writes that the ministry is "in Egypt", which the article never says. Before real use, this needs a filter on the training data, a number check on the output, or both. Neither is built here.

### Training

<!-- training -->
| Model | Articles | Steps | Hours | Samples/s | Peak VRAM (GB) | Validation loss |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-3B | 12000 | 750 | 0.88 | 3.80 | 4.96 | 1.386 (step 100) -> 1.328 |
| Qwen2.5-7B | 12000 | 750 | 3.75 | 0.89 | 5.81 | 1.257 (step 100) -> 1.210 |
<!-- /training -->

![Loss 3B](results/charts/loss_3b.png)
![Loss 7B](results/charts/loss_7b.png)

Both runs use the same 12,000 articles, rank 16, learning rate 1e-4 and an effective batch size of 16. The regular spikes in training loss come from grouping articles by length: each cycle starts with the longest ones. Validation loss is the better guide, and it flattened out near the end of both runs.

### Serving speed

Measured end to end through the API, with a different article in every request.

<!-- benchmarks -->
| Model | Concurrent | Req/s | Output tok/s | Total tok/s | p50 (s) | p95 (s) | Requests | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3B, 4-bit | 1 | 1.81 | 83 | 1512 | 0.55 | 0.77 | 109 | 0 |
| 3B, 4-bit | 5 | 4.64 | 210 | 3804 | 1.03 | 1.63 | 280 | 0 |
| 3B, 4-bit | 10 | 5.67 | 257 | 4610 | 1.69 | 2.72 | 343 | 0 |
| 3B, 4-bit | 20 | 6.13 | 281 | 5152 | 3.12 | 5.01 | 373 | 0 |
| 3B, 8-bit | 1 | 1.41 | 64 | 1204 | 0.70 | 0.94 | 85 | 0 |
| 3B, 8-bit | 5 | 3.92 | 178 | 3211 | 1.22 | 1.88 | 242 | 0 |
| 3B, 8-bit | 10 | 5.07 | 226 | 4135 | 1.88 | 3.17 | 309 | 0 |
| 3B, 8-bit | 20 | 5.85 | 265 | 4778 | 3.28 | 5.25 | 356 | 0 |
| 7B, 4-bit | 1 | 0.35 | 14 | 321 | 2.74 | 4.41 | 21 | 0 |
| 7B, 4-bit | 5 | 1.07 | 45 | 903 | 4.57 | 6.03 | 67 | 0 |
| 7B, 4-bit | 10 | 1.07 | 46 | 846 | 8.84 | 11.49 | 74 | 0 |
| 7B, 4-bit | 20 | 1.04 | 46 | 849 | 18.33 | 20.33 | 81 | 0 |

GPU memory in use during the test, desktop apps included: 3B, 4-bit: 5.8 GB, 3B, 8-bit: 5.8 GB, 7B, 4-bit: 7.0 GB.
<!-- /benchmarks -->

![Throughput](results/charts/throughput.png)
![Latency](results/charts/latency_p95.png)

- **4-bit or 8-bit:** 4-bit is 30% faster for a single request and 6% faster at 20 requests. The quality difference is within the margin of error, so 4-bit is the default.
- **3B or 7B:** 7B is better but about six times slower at 20 requests. On 8 GB it only fits with CUDA graphs turned off and 4 requests at a time, so part of the gap comes from those settings.
- fp16 was not tested. Its weights alone need 6.2 GB.
- The single-request p95 for 7B comes from only 21 requests, so treat it as approximate.

### Quality of the served model

The same 500 articles, sent through the live API:

<!-- live -->
| Served model | Succeeded | ROUGE-1 | ROUGE-2 | ROUGE-L | Seconds |
| --- | --- | --- | --- | --- | --- |
| 3b-gptq-int4 | 500/500 | 27.28 | 11.42 | 23.17 | 94 |
| 3b-gptq-int8 | 500/500 | 27.52 | 11.64 | 23.73 | 105 |
| 7b-gptq-int4 | 500/500 | 29.63 | 12.88 | 25.25 | 470 |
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
docker compose up -d        # official vLLM image (this path was not tested here)
```

To serve 7B instead, add `-f docker-compose.7b.yml` and point `ADAPTER_DIR` at the 7B adapter.

If the official vLLM image does not fit on your disk, use the variant that produced the numbers above:

```bash
bash scripts/setup_vllm.sh
docker compose -f docker-compose.yml -f docker-compose.lowdisk.yml up -d
```

Then:

```bash
curl -X POST localhost:8080/summarize -H "Content-Type: application/json" -d '{"text": "..."}'
python demo/app.py                                                   # demo at http://localhost:7860
python benchmarks/load_test.py --label "3B, 4-bit" --out results/benchmarks/3b-gptq-int4.json
python scripts/eval_live.py --out results/live_eval_3b-gptq-int4.json   # needs PYTHONPATH=src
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
- XL-Sum is licensed CC BY-NC-SA 4.0 and Qwen2.5-3B has a research licence, so the fine-tuned models are for research and portfolio use only.
