"""Download large wheels over parallel connections and verify them against PyPI hashes.

usage: fetch_wheels.py requirements.lock wheel_dir
"""

import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MIN_BYTES = 20_000_000


def pick(line: str) -> dict | None:
    name, version = line.split(";")[0].strip().split("==")
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name.split('[')[0]}/{version}/json", timeout=60) as r:
        files = json.load(r)["urls"]
    for f in files:
        n = f["filename"]
        tag_ok = re.search(r"-(cp312-cp312|cp3\d+-abi3|py3-none|py2\.py3-none)-", n)
        if n.endswith("x86_64.whl") and "linux" in n and "musl" not in n and tag_ok and f["size"] > MIN_BYTES:
            return f
    return None


def fetch(f: dict, out: Path) -> str:
    path = out / f["filename"]
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", path, f["url"]], check=True)
    with open(path, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != f["digests"]["sha256"]:
        path.unlink()
        raise RuntimeError(f"hash mismatch for {path.name}")
    return f"{path.name} {f['size'] / 1e6:.0f} MB"


def main() -> None:
    lock, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    pins = [line for line in lock.read_text().splitlines() if re.match(r"^[A-Za-z0-9]", line) and "==" in line]
    with ThreadPoolExecutor(8) as pool:
        files = [f for f in pool.map(pick, pins) if f and not (out / f["filename"]).exists()]
        for message in pool.map(lambda f: fetch(f, out), files):
            print(message, flush=True)


if __name__ == "__main__":
    main()
