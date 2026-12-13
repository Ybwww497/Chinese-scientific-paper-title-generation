"""Validate UTF-8 CSV against the exact test ID set."""
import argparse
import csv
from pathlib import Path

from common import read_jsonl
from data_split import validate_ids
from metric import normalize


def check_submission(sub, test):
    expected = validate_ids(read_jsonl(test))
    seen = set()
    unusual = 0
    with open(sub, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, None) != ["id", "title"]:
            raise ValueError("expected header id,title")
        for fields in reader:
            if len(fields) != 2:
                raise ValueError(f"line {reader.line_num}: expected two columns")
            key, title = fields
            if key not in expected or key in seen:
                raise ValueError(f"unexpected or duplicate id: {key!r}")
            if len(title.splitlines()) != 1 or title != title.splitlines()[0] or not normalize(title):
                raise ValueError(f"empty or multiline title: {key}")
            seen.add(key)
            unusual += not 8 <= len(title) <= 40
    if seen != expected:
        raise ValueError(f"missing {len(expected - seen)} test ids")
    return len(seen), unusual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sub", required=True, type=Path)
    parser.add_argument("--test", type=Path, default=Path("data/raw/test.jsonl"))
    args = parser.parse_args()
    try:
        n, unusual = check_submission(args.sub, args.test)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"PASS: {n} rows, {unusual} outside recommended 8-40 characters")
