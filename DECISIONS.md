# Decisions

| # | Decision | Why |
|---|---|---|
| 1 | Dataset: Arabic XL-Sum (`csebuetnlp/xlsum`), read from the original archive | It loads: 37,519 / 4,689 / 4,689 official rows. Reading the archive avoids the old loading script. |
| 2 | Fixed test set: 500 rows drawn from the official test split with seed 42 | The same rows score every model. `data/dataset_info.json` stores the file hashes. |
| 3 | Training rows that share a text, URL or summary with validation or test are dropped | Prevents leakage. |
| 4 | Dataset text is not committed | The licence is CC BY-NC-SA. `scripts/prepare_data.py` rebuilds identical files. |
| 5 | Custom Arabic tokenizer for ROUGE | The default `rouge-score` tokenizer keeps only `[a-z0-9]`, so Arabic words are dropped. |
| 6 | The baseline prompt asks for one sentence of about 25 words, and is the same prompt used in training | Reference summaries have a median of 23 words. Without this, part of the gain would only be length matching. |
| 7 | A lead-1 baseline (first sentence of the article) is also reported | It is a well-known strong baseline for news. |
| 8 | Before and after are both evaluated in 4-bit with greedy decoding | Only the adapter differs. |
| 9 | Articles are cut at 1,024 tokens in training, evaluation and serving | Keeps memory within budget, and all stages see the same input. |
| 10 | No desktop apps were closed | They use about 2 GB of the 8 GB VRAM, but closing them could lose open work. The budget for this project is therefore about 6 GB. |
| 11 | Sleep settings were not changed | Sleep and hibernate on AC power were already set to "never". |
| 12 | Models and Python environments live in WSL (`~/allm`), not in this folder | The Linux file system is much faster than `/mnt/c`. |
| 13 | vLLM runs in Docker from an environment mounted from WSL (`docker-compose.lowdisk.yml`) | The official image is about 10 GB compressed and does not fit on this disk. `docker-compose.yml` alone uses the official image, but that path was not run here. |
| 14 | Serving loads the LoRA adapter at runtime on Qwen's official GPTQ checkpoints, instead of merging | Merging needs the 6.2 GB full-precision model plus new quantized copies, which do not fit on this disk. It also allows a direct 4-bit vs 8-bit comparison. |
| 15 | fp16 is not benchmarked | The weights alone are 6.2 GB, and desktop apps already use about 2 GB of the 8 GB. |
| 16 | 12,000 training rows, one epoch, for the 3B model | About 65 minutes on this GPU, which leaves time for serving and a 7B run. |
| 17 | The 7B run comes last | It is optional and needs 5.6 GB of disk, so the required parts come first. |
| 18 | 7B uses the same 12,000 articles and settings as 3B | Makes the comparison fair. |
| 19 | 3B in 4-bit is the default model | On this GPU it is about six times faster than 7B at 20 requests, while 7B scores about 12% higher on ROUGE-L. |
| 20 | BERTScore uses `bert-base-multilingual-cased`, layer 9, on the CPU | It is the library's default for Arabic. The GPU path in torch 2.14 needs a C compiler. |
