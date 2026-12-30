import pytest

from arabic_llm.metrics import ArabicTokenizer, lead_sentence, paired_bootstrap, rouge_per_example
from arabic_llm.prompt import build_messages


def test_tokenizer_keeps_arabic_and_ignores_diacritics():
    assert ArabicTokenizer().tokenize("أعلنَت الوزارةُ، اليوم!") == ["اعلنت", "الوزارة", "اليوم"]


def test_rouge_identical_and_disjoint():
    same, other = rouge_per_example(["افتتاح مستشفى جديد", "كلمة واحدة"], ["افتتاح مستشفى جديد", "نص مختلف"])
    assert same["rouge1"] == same["rouge2"] == same["rougeL"] == pytest.approx(100)
    assert other["rouge1"] == 0


def test_rouge_partial_overlap():
    score = rouge_per_example(["افتتاح مستشفى"], ["افتتاح مستشفى جديد كبير"])[0]
    assert score["rouge1"] == pytest.approx(2 * 1.0 * 0.5 / 1.5 * 100)


def test_length_mismatch_is_an_error():
    with pytest.raises(ValueError, match="length"):
        rouge_per_example(["a"], [])


def test_lead_sentence():
    assert lead_sentence("جملة أولى. جملة ثانية.") == "جملة أولى."


def test_bootstrap_interval_contains_the_mean():
    r = paired_bootstrap([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 3.0, 6.0], rounds=500)
    assert r["mean_diff"] == pytest.approx(1.25)
    assert r["ci95_low"] <= 1.25 <= r["ci95_high"]


def test_prompt_contains_the_article():
    messages = build_messages("  نص الخبر  ")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"].endswith("الخبر:\nنص الخبر")
