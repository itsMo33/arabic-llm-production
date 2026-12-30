"""Arabic-aware ROUGE, a lead baseline, and a paired bootstrap.

The default rouge-score tokenizer keeps only [a-z0-9], so on Arabic it scores
almost nothing. ArabicTokenizer keeps Arabic words and removes diacritics.
"""

import random
import re
import unicodedata

_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
_WORD = re.compile(r"\w+")
_SENTENCE_END = re.compile(r"(?<=[.!؟?])\s+|\n+")
ROUGE_KEYS = ("rouge1", "rouge2", "rougeL")


def normalize_arabic(text: str) -> str:
    text = _DIACRITICS.sub("", unicodedata.normalize("NFKC", text))
    return re.sub("[إأآ]", "ا", text).lower()


class ArabicTokenizer:
    def tokenize(self, text: str) -> list[str]:
        return _WORD.findall(normalize_arabic(text))


def rouge_per_example(predictions: list[str], references: list[str]) -> list[dict[str, float]]:
    """ROUGE F1 for every example, on a 0-100 scale."""
    from rouge_score import rouge_scorer

    if len(predictions) != len(references):
        raise ValueError("predictions and references differ in length")
    scorer = rouge_scorer.RougeScorer(list(ROUGE_KEYS), tokenizer=ArabicTokenizer())
    out = []
    for pred, ref in zip(predictions, references, strict=True):
        scores = scorer.score(ref, pred)
        out.append({k: scores[k].fmeasure * 100 for k in ROUGE_KEYS})
    return out


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def lead_sentence(article: str) -> str:
    """Extractive baseline: the first sentence of the article."""
    return _SENTENCE_END.split(article.strip(), maxsplit=1)[0]


def paired_bootstrap(before: list[float], after: list[float], rounds: int = 2000) -> dict:
    """95% confidence interval for the mean of (after - before), paired by example."""
    rng = random.Random(0)
    diffs = [b - a for a, b in zip(before, after, strict=True)]
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(rounds))
    return {
        "mean_diff": sum(diffs) / n,
        "ci95_low": means[int(rounds * 0.025)],
        "ci95_high": means[int(rounds * 0.975) - 1],
    }
