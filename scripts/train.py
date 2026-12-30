"""QLoRA fine-tuning with Unsloth. Safe to re-run: it resumes from the last checkpoint."""

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # no optional kernels downloaded from the Hub

import unsloth  # noqa: F401  isort: skip  (must be imported before transformers)

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint
from unsloth import FastLanguageModel

from arabic_llm.data import read_jsonl, training_example


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, rows):
        width = max(len(r["input_ids"]) for r in rows)

        def pad(key, value):
            return torch.tensor([r[key] + [value] * (width - len(r[key])) for r in rows])

        mask = [[1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"])) for r in rows]
        return {
            "input_ids": pad("input_ids", self.pad_id),
            "labels": pad("labels", -100),
            "attention_mask": torch.tensor(mask),
        }


class RunLog(TrainerCallback):
    """Appends loss, elapsed time and GPU memory to a JSONL file that survives restarts."""

    def __init__(self, path: Path):
        self.path = path
        self.start = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        device_free, device_total = torch.cuda.mem_get_info()
        row = {
            "step": state.global_step,
            "session_seconds": round(time.time() - self.start, 1),
            "torch_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
            "device_used_gb": round((device_total - device_free) / 1e9, 3),
            **(logs or {}),
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--train-rows", type=int, default=12000)
    p.add_argument("--val-rows", type=int, default=200)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--save-steps", type=int, default=50)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(a.model, max_seq_length=1536, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model,
        r=a.rank,
        lora_alpha=a.rank,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    train = [training_example(tokenizer, r) for r in read_jsonl(a.data / "train.jsonl", a.train_rows)]
    val = [training_example(tokenizer, r) for r in read_jsonl(a.data / "val.jsonl", a.val_rows)]
    lengths = sorted(r["length"] for r in train)
    print("rows", len(train), "median tokens", lengths[len(lengths) // 2], "max", lengths[-1], flush=True)

    args = TrainingArguments(
        output_dir=str(a.out / "checkpoints"),
        num_train_epochs=1,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        weight_decay=0.01,
        optim="adamw_8bit",
        bf16=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=100,
        save_steps=a.save_steps,
        save_total_limit=2,
        train_sampling_strategy="group_by_length",
        remove_unused_columns=False,
        prediction_loss_only=True,
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ListDataset(train),
        eval_dataset=ListDataset(val),
        data_collator=Collator(tokenizer.pad_token_id),
        callbacks=[RunLog(a.out / "train_log.jsonl")],
    )
    ckpt_dir = a.out / "checkpoints"
    last = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.exists() else None
    print("resuming from", last, flush=True)
    result = trainer.train(resume_from_checkpoint=last)
    final_eval = trainer.evaluate()
    model.save_pretrained(a.out / "adapter")
    tokenizer.save_pretrained(a.out / "adapter")
    summary = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "resumed_from": last,
        "steps": trainer.state.global_step,
        "median_tokens": lengths[len(lengths) // 2],
        "metrics": result.metrics,
        "final_eval_loss": final_eval["eval_loss"],
        "torch_peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
    }
    (a.out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
