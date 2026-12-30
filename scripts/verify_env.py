"""Check installed packages against the hashes in their RECORD files.

usage: verify_env.py site_packages   (prints the damaged packages)
"""

import base64
import csv
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def check(record: Path) -> str | None:
    root = record.parent.parent
    try:
        rows = list(csv.reader(record.read_text(encoding="utf-8").splitlines()))
    except (OSError, UnicodeDecodeError):
        rows = []
    if not rows:
        return f"{record.parent.name}: unreadable RECORD"
    for name, digest, *_ in rows:
        path = root / name
        if not digest.startswith("sha256=") or name.startswith("../"):
            continue
        if not path.exists():
            return f"{record.parent.name}: missing {name}"
        with open(path, "rb") as f:
            actual = base64.urlsafe_b64encode(hashlib.file_digest(f, "sha256").digest()).decode().rstrip("=")
        if actual != digest[7:]:
            return f"{record.parent.name}: damaged {name}"
    return None


def main() -> None:
    root = Path(sys.argv[1])
    folders = sorted(root.glob("*.dist-info"))
    bad = [f"{d.name}: no RECORD" for d in folders if not (d / "RECORD").exists()]
    with ThreadPoolExecutor(4) as pool:
        bad += [r for r in pool.map(check, sorted(root.glob("*.dist-info/RECORD"))) if r]
    print("\n".join(bad) or f"{len(folders)} packages OK")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
