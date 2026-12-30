"""Download Arabic XL-Sum and write the train / validation / test files.

The official splits are kept. Training rows that share an article, URL or
summary with validation or test are dropped, then a fixed test sample is drawn.
"""

import argparse
import hashlib
import io
import json
import random
import tarfile
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/main/data/arabic_XLSum_v2.0.tar.bz2"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--test-size", type=int, default=500)
    p.add_argument("--val-size", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    blob = urllib.request.urlopen(URL, timeout=300).read()
    raw = {}
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        for member in tar:
            if member.isfile():
                split = member.name.rsplit("_", 1)[1].removesuffix(".jsonl")
                lines = tar.extractfile(member).read().decode("utf-8").splitlines()
                raw[split] = [json.loads(line) for line in lines if line.strip()]

    held_out = {(k, r[k].strip()) for s in ("val", "test") for r in raw[s] for k in ("text", "url", "summary")}
    seen, train = set(), []
    for r in raw["train"]:
        text = r["text"].strip()
        if text in seen or any((k, r[k].strip()) in held_out for k in ("text", "url", "summary")):
            continue
        if len(r["summary"].split()) < 5 or len(text.split()) < 50:
            continue
        seen.add(text)
        train.append(r)

    rng = random.Random(a.seed)
    rng.shuffle(train)
    splits = {
        "train": train,
        "val": rng.sample(sorted(raw["val"], key=lambda r: r["id"]), a.val_size),
        "test": rng.sample(sorted(raw["test"], key=lambda r: r["id"]), a.test_size),
    }
    info = {"source": URL, "seed": a.seed, "official_rows": {k: len(v) for k, v in raw.items()}}
    for name, rows in splits.items():
        body = "".join(
            json.dumps({k: r[k] for k in ("id", "text", "summary")}, ensure_ascii=False) + "\n" for r in rows
        )
        (a.out / f"{name}.jsonl").write_text(body, encoding="utf-8", newline="\n")
        info[name] = {"rows": len(rows), "sha256": hashlib.sha256(body.encode()).hexdigest()}
    (a.out / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n", newline="\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
