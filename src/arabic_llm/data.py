"""Dataset loading and tokenization shared by training and evaluation."""

import json
from pathlib import Path

from .prompt import build_messages

MAX_ARTICLE_TOKENS = 1024
MAX_NEW_TOKENS = 96


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit]


def truncate_article(tokenizer, article: str, max_tokens: int = MAX_ARTICLE_TOKENS) -> str:
    ids = tokenizer(article, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return article
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=True).rstrip("\ufffd")


def prompt_text(tokenizer, article: str) -> str:
    messages = build_messages(truncate_article(tokenizer, article))
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def training_example(tokenizer, row: dict) -> dict:
    """Prompt tokens are masked with -100, so loss covers only the summary."""
    prompt = tokenizer(prompt_text(tokenizer, row["text"]), add_special_tokens=False)["input_ids"]
    answer = tokenizer(row["summary"].strip() + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    return {
        "input_ids": prompt + answer,
        "labels": [-100] * len(prompt) + answer,
        "length": len(prompt) + len(answer),
    }
