"""Count invented numbers, foreign characters and unfinished sentences in prediction files."""

import argparse
import json
from pathlib import Path

from arabic_llm.checks import has_foreign_script, is_unfinished, numbers, unsupported_numbers
from arabic_llm.data import read_jsonl


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    p.add_argument("--preds", nargs="+", required=True, help="name=path")
    p.add_argument("--out", type=Path, default=Path("results/error_analysis.json"))
    a = p.parse_args()

    test = {r["id"]: r for r in read_jsonl(a.data)}
    systems = {"Reference summaries": {i: r["summary"] for i, r in test.items()}}
    for spec in a.preds:
        name, path = spec.split("=", 1)
        systems[name] = {r["id"]: r["prediction"] for r in read_jsonl(path)}
        if systems[name].keys() != test.keys():
            raise SystemExit(f"{name}: predictions do not cover the test set exactly")
    report = {}
    for name, preds in systems.items():
        report[name] = {
            "rows": len(preds),
            "with_numbers": sum(bool(numbers(t)) for t in preds.values()),
            "with_unsupported_number": sum(bool(unsupported_numbers(t, test[i]["text"])) for i, t in preds.items()),
            "foreign_script": sum(map(has_foreign_script, preds.values())),
            "unfinished": sum(map(is_unfinished, preds.values())),
        }
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
