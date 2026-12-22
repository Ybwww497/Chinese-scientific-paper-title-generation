"""Rescore saved BART predictions against unmodified validation titles."""
import argparse
import json

from common import read_jsonl, resolve
from metric import corpus_rouge_l


def score(rows, predictions):
    refs = {str(r["id"]): r["title"] for r in rows}
    preds = {str(r["id"]): r["pred"] for r in predictions}
    if not refs or len(refs) != len(rows) or len(preds) != len(predictions):
        raise ValueError("Empty validation set or duplicate IDs")
    if refs.keys() != preds.keys():
        raise ValueError("Prediction IDs differ from validation IDs")
    ordered = [preds[key] for key in refs]
    return {
        "n": len(refs),
        "rouge_l_f1": corpus_rouge_l(ordered, list(refs.values())),
        "mean_ref_len": sum(map(len, refs.values())) / len(refs),
        "mean_pred_len": sum(map(len, ordered)) / len(refs),
        "empty_predictions": sum(not p.strip() for p in ordered),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions")
    parser.add_argument("--val", default="data/processed/val.jsonl")
    args = parser.parse_args()
    result = score(read_jsonl(resolve(args.val)), read_jsonl(resolve(args.predictions)))
    print(json.dumps(result, indent=2))
