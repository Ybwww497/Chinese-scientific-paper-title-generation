"""Rebuild the v1 split from data_split.py outputs without changing validation."""
import argparse
import hashlib
import random
from pathlib import Path

from common import read_jsonl, write_jsonl
from metric import normalize


def digest(row):
    return hashlib.sha256(normalize(row["abstract"]).encode()).digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    train = read_jsonl("data/processed/train.jsonl")
    val = read_jsonl("data/processed/val.jsonl")
    if len(train) != 300905 or len(val) != 15837:
        parser.error("Unexpected split sizes. Check data_split.py inputs and seed.")
    if len({r["id"] for r in train + val}) != len(train) + len(val):
        parser.error("Duplicate IDs in train or validation")
    random.Random(42).shuffle(train)
    sft, pool = train[:-20000], train[-20000:]
    excluded = {digest(row) for row in sft + val}
    clean = [row for row in pool if digest(row) not in excluded]
    for name, rows in [("train_sft", sft), ("train_pref_pool", pool),
                       ("pref_pool_clean", clean)]:
        path = args.output / (name + ".jsonl")
        write_jsonl(rows, path)
        print(path, len(rows))


if __name__ == "__main__":
    main()
