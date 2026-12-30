# Progress log

## 2026-12-30
- 21:18 Checked the machine: RTX 3070 works in WSL and Docker. Only 28.7 GB is free on C:, and desktop apps hold about 2 GB of VRAM.
- 21:20 Created the repo and started installing the training environment. The parent folder `C:\Users\moh20` is itself a git repo; this project has its own separate repo.
- 21:25 Built the data splits: 37,079 train rows after leakage checks, 200 validation, 500 test.
- 21:30 Wrote the API, unit tests, CI, compose stack, dashboard, load test, live evaluation and demo. 23 tests pass.
- Problem: PyTorch and CUDA wheels download at about 5 MB/s. Fix: none needed, other parts were built meanwhile.
