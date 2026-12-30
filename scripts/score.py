"""Score prediction files with Arabic-aware ROUGE and BERTScore, and compare pairs of systems."""

import argparse
import json
from pathlib import Path

from arabic_llm.data import read_jsonl
from arabic_llm.metrics import ROUGE_KEYS, lead_sentence, mean, paired_bootstrap, rouge_per_example


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    p.add_argument("--preds", nargs="+", required=True, help="name=path")
    p.add_argument("--compare", nargs="*", default=[], help="after=before pairs of names")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-bertscore", action="store_true")
    p.add_argument("--device", default="cpu", help="for BERTScore; cuda needs a C compiler with torch 2.14")
    a = p.parse_args()

    test = {r["id"]: r for r in read_jsonl(a.data)}
    ids = sorted(test)
    refs = [test[i]["summary"] for i in ids]
    systems = {}
    for spec in a.preds:
        name, path = spec.split("=", 1)
        preds = {r["id"]: r["prediction"] for r in read_jsonl(path)}
        if missing := set(ids) - set(preds):
            raise SystemExit(f"{name}: {len(missing)} test rows have no prediction")
        systems[name] = [preds[i] for i in ids]
    systems["lead-1"] = [lead_sentence(test[i]["text"]) for i in ids]

    scorer = None
    if not a.no_bertscore:
        from bert_score import BERTScorer

        scorer = BERTScorer(model_type="bert-base-multilingual-cased", num_layers=9, device=a.device)
    per = {}
    for name, preds in systems.items():
        rouge = rouge_per_example(preds, refs)
        per[name] = {k: [r[k] for r in rouge] for k in ROUGE_KEYS}
        if scorer:
            f1 = scorer.score([x or "." for x in preds], refs, batch_size=32)[2]
            per[name]["bertscore_f1"] = [float(x) * 100 for x in f1]
        per[name]["words"] = [float(len(x.split())) for x in preds]

    report = {"test_rows": len(ids), "reference_words": mean([len(r.split()) for r in refs])}
    report["scores"] = {n: {k: mean(v) for k, v in m.items()} for n, m in per.items()}
    report["pairs"] = dict(pair.split("=", 1) for pair in a.compare)
    report["comparisons"] = {
        after: {
            k: {
                **paired_bootstrap(per[before][k], v),
                "relative_pct": (mean(v) / mean(per[before][k]) - 1) * 100,
            }
            for k, v in per[after].items()
            if k != "words"
        }
        for after, before in report["pairs"].items()
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["scores"], indent=2))


if __name__ == "__main__":
    main()
