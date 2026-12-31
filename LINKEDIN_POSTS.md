# LinkedIn post drafts

Every number comes from the files in `results/`. Add the repository link once it is public.

## 1. The build

I took an open Arabic LLM from fine-tuning to a monitored API, all on one gaming GPU (RTX 3070, 8 GB).

The task: summarize an Arabic news article in one sentence.

What I built:
- QLoRA fine-tuning of Qwen2.5 3B and 7B on 12,000 BBC Arabic articles
- vLLM in Docker, with a FastAPI service in front
- Prometheus and Grafana for latency, tokens per second and errors
- An evaluation script that sends 500 test articles through the live API
- Unit tests and a CI workflow

The biggest problem was not the model. Early on, my disk filled up and took WSL down with it. The cause: PyTorch had asked for 11 GB on an 8 GB card, and Windows was quietly moving the rest to disk.

Another lesson: the standard ROUGE package ignores Arabic letters. If you evaluate Arabic with the default settings, your scores mean nothing. I had to write an Arabic tokenizer first.

Next post: what 53 minutes of training changed.

#LLM #ArabicNLP #MLOps

## 2. The training results

53 minutes of training on a gaming GPU improved Arabic summaries by 67%.

Results on 500 articles the models never saw (ROUGE-L, before and after):
- Qwen2.5 3B: 13.8 to 23.0 (+67%), trained in 53 minutes
- Qwen2.5 7B: 15.0 to 25.9 (+72%), trained in 3.75 hours

The fine-tuned 3B model beats the original 7B model. Both runs stayed under 6 GB of GPU memory.

Fine-tuning also fixed something you notice at once: the original 3B model put Chinese characters into 55 of 500 Arabic summaries. After training, 2.

But the scores hide a problem. Among summaries that contain numbers, the share with a number that is not in the article went from 15% to 56% for 3B. The model learned it from the human summaries, which often add dates and figures from outside the article.

If I had only looked at ROUGE, I would have missed it. Read your model's outputs.

#LLM #FineTuning #ArabicNLP

## 3. The production benchmarks

How much traffic can an 8 GB gaming GPU handle? I load-tested my Arabic summarizer to find out.

Fine-tuned Qwen2.5 3B in 4-bit, served with vLLM, measured through the full API:
- 1 user: 0.55 s median, 83 output tokens/s
- 5 users: 1.03 s median, 210 output tokens/s
- 10 users: 1.69 s median, 257 output tokens/s
- 20 users: 3.12 s median, 281 output tokens/s

1,105 requests, zero errors.

What I learned:
- 4-bit was 30% faster than 8-bit for one user, and the quality difference was within the margin of error.
- The 7B model writes better summaries but reached only 46 tokens/s. It barely fits in 8 GB, so I had to turn off some of vLLM's optimizations.
- Going from 10 to 20 users added 9% more throughput and almost doubled the wait. On this GPU, about 10 at a time is the sweet spot.

For this hardware I would ship the 3B model.

#LLM #vLLM #MLOps
