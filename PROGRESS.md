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
