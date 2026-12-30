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
