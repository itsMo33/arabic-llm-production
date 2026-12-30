# Progress log

## 2026-12-30
- 21:18 Checked the machine: RTX 3070 works in WSL and Docker. Only 28.7 GB is free on C:, and desktop apps hold about 2 GB of VRAM.
- 21:20 Created the repo and started installing the training environment. The parent folder `C:\Users\moh20` is itself a git repo; this project has its own separate repo.
- 21:25 Built the data splits: 37,079 train rows after leakage checks, 200 validation, 500 test.
- 21:30 Wrote the API, unit tests, CI, compose stack, dashboard, load test, live evaluation and demo. 23 tests pass.
- Problem: uv downloaded the CUDA wheels at 3-5 MB/s over one connection. Fix: `scripts/fetch_wheels.py` downloads them in parallel and checks the hashes (about 27 MB/s).
- Problem: transformers 5 downloaded optional Triton kernels that need a C compiler. Fix: `USE_HUB_KERNELS=NO`.
- 21:33 Started the 3B baseline.
- **Problem: drive C: filled up completely and WSL crashed.** Cause: during evaluation PyTorch's memory pool grew to 11 GB, Windows moved the excess to its pagefile (13.7 GB), and the vLLM install was running at the same time. I restarted WSL. No results were lost and the baseline resumed at row 176.
  Fixes: free the memory pool between batches, a disk guard that stops downloads below 4 GB free, and one shared copy of PyTorch for both environments. The crash damaged 3 cached packages. I found them by checking hashes and reinstalled them.
- 21:45 Baseline finished on 500 articles: ROUGE-1 16.1, ROUGE-2 3.9, ROUGE-L 13.8, BERTScore 70.4.
- 21:48 Started QLoRA training on 12,000 articles (750 steps, about 5 s each).
- 21:55 Checked the API, Prometheus and Grafana containers together, without the model.
- 22:42 3B training finished: 750 steps in 53 minutes, 4.96 GB peak, validation loss 1.386 -> 1.328.
- 3B after training: ROUGE-1 27.0 (+68%), ROUGE-2 11.3 (+191%), ROUGE-L 23.0 (+67%), BERTScore 75.3 (+7%).
- Problem: BERTScore on the GPU needs a C compiler with torch 2.14. Fix: it runs on the CPU.
- Problem: the first live request returned 500. The API had tokenizers 1.0, which has a new interface, and the unit tests did not cover that path. Fix: pinned 0.23.3, the version used in training, and added tests.
- Benchmarked 4-bit and 8-bit serving at 1, 5, 10 and 20 concurrent requests with no errors. Both score the same within the margin of error, so 4-bit is the default.
- Checked outputs beyond ROUGE: fine-tuning removed most stray Chinese characters and unfinished sentences, but the model now states numbers that are not in the article more often. See the README.
- 23:09 Deleted the 8-bit and the 3B training base model from WSL to make room for 7B. Both can be downloaded again.
- 23:16 Started the 7B baseline, training and evaluation (3 to 4 hours).
- Problem: the 7B evaluation ran out of GPU memory on the longest articles at batch size 8. Fix: batch size 4; it resumed at row 304.
- Problem: the disk guard stopped 7B at 1.6 GB free, because Windows reserves pagefile space for GPU memory. Fix: created `C:\Users\moh20\.wslconfig` with `memory=6GB` and restarted WSL. Free space then stayed at 9.2 GB. The file is temporary.
- 23:29 The 7B baseline finished. The first training batch then failed with a CUDA assertion. Cause: the longest example has 1,568 tokens and the model was loaded with a limit of 1,536. Fix: limit raised to 2,048. The 3B run had the same limit and did not fail.
- 23:35 7B training is running at about 18 to 20 s per step (750 steps, about 4 hours), with 5.8 GB peak VRAM and 3.5 GB of disk free.
