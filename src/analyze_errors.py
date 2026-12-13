"""Join validation predictions by ID and export cases for factual review."""
import argparse
import csv
import re
import unicodedata
from pathlib import Path

from common import read_jsonl
from data_split import validate_ids
from metric import rouge_l

TOKEN = re.compile(r"\d+(?:\.\d+)?%?|[A-Za-z][A-Za-z0-9-]*")


def tokens(text):
    return set(TOKEN.findall(unicodedata.normalize("NFKC", text).lower()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--val", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/error_cases.csv"))
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    val, preds = read_jsonl(args.val), read_jsonl(args.preds)
    if validate_ids(preds) != validate_ids(val) or args.limit < 1:
        parser.error("expected matching ID sets and positive limit")
    lookup = {str(r["id"]): r for r in val}
    cases = []
    flagged = copied = 0
    for row in preds:
        source = lookup[str(row["id"])]
        pred, ref, abstract = row["pred"], source["title"], source["abstract"]
        missing = sorted(tokens(pred) - tokens(abstract))
        flagged += bool(missing)
        copied += bool(pred) and pred in abstract
        cases.append((rouge_l(pred, ref), row["id"], pred, ref, " ".join(missing), abstract))
    cases.sort(key=lambda case: case[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rouge_l", "id", "pred", "title", "unmatched_tokens", "abstract"])
        writer.writerows(cases[:args.limit])
    print(f"n={len(cases)} exact_substrings={copied} unmatched_tokens_in={flagged} "
          f"zero_scores={sum(c[0] == 0 for c in cases)}")


if __name__ == "__main__":
    main()
