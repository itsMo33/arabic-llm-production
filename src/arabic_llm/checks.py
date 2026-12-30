"""Simple output checks that ROUGE does not cover."""

import re

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_CJK = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_SENTENCE_END = (".", "!", "؟", '"', "»")


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+", text.translate(_DIGITS)))


def unsupported_numbers(summary: str, article: str) -> set[str]:
    """Numbers in the summary that never appear as digits in the article."""
    return numbers(summary) - numbers(article)


def has_foreign_script(text: str) -> bool:
    """True if Chinese or Japanese characters leaked into the text."""
    return bool(_CJK.search(text))


def is_unfinished(text: str) -> bool:
    return not text.rstrip().endswith(_SENTENCE_END)
