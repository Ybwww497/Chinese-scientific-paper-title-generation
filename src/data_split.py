"""Deterministic holdout, keeping identical cleaned abstracts together."""
import argparse
import random
from pathlib import Path

from common import read_jsonl, setup_logging, write_jsonl


def validate_ids(rows):
    seen = set()
    for i, row in enumerate(rows, 1):
        key = row.get("id")
        if type(key) not in (str, int) or not str(key).strip() or str(key) in seen:
            raise ValueError(f"invalid or duplicate id at record {i}: {key!r}")
        seen.add(str(key))
    if not seen:
        raise ValueError("empty dataset")
    return seen


def split(rows, seed=42, ratio=0.05):
    validate_ids(rows)
    groups = {}
    for row in rows:
        for field in ("abstract", "title"):
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"missing {field} for {row['id']}")
            row[field] = " ".join(value.split())
        key = row["abstract"]
        groups[key] = groups.get(key, 0) + 1

    if len(groups) < 2 or not 0 < ratio < 1:
        raise ValueError("need two distinct abstracts and 0 < ratio < 1")
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    target = max(1, round(len(rows) * ratio))
    held_out = set()
    count = 0
    for key in keys[:-1]:
        held_out.add(key)
        count += groups[key]
        if count >= target:
            break
    train, val = [], []
    for row in rows:
        (val if row["abstract"] in held_out else train).append(row)
    return train, val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratio", type=float, default=0.05)
    args = parser.parse_args()
    if args.input.resolve().parent == args.output.resolve():
        parser.error("use a separate output directory")
    log, _ = setup_logging("data_split")
    train, val = split(read_jsonl(args.input), args.seed, args.ratio)
    write_jsonl(train, args.output / "train.jsonl")
    write_jsonl(val, args.output / "val.jsonl")
    log.info("%s train=%d val=%d", args, len(train), len(val))


if __name__ == "__main__":
    main()
