"""Extract a title using first clause, TF-IDF or TextRank within each abstract."""
import argparse
import csv
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

from common import read_jsonl, setup_logging, write_jsonl
from data_split import validate_ids
from metric import corpus_rouge_l, normalize
from postprocess import extractive_fallback

METHODS = ("first", "tfidf", "textrank")
BOUNDARY = re.compile(r"[。；;！？!?，,\n]|(?<!\d)\.|\.(?!\d)")
INTRO = re.compile(r"^(?:摘要[:：]?|本文|该文|文章|论文|本研究)\s*")


def rank(clauses, method):
    terms = []
    df = Counter()
    for clause in clauses:
        text = normalize(clause)
        counts = Counter(zip(text, text[1:]))
        df.update(counts.keys())
        terms.append(counts)
    n = len(terms)
    vectors = [{k: v * (1 + math.log((1 + n) / (1 + df[k]))) for k, v in t.items()}
               for t in terms]
    norms = [math.sqrt(sum(x*x for x in v.values())) or 1 for v in vectors]
    if method == "tfidf":
        # Cosine similarity with the sum of all clause vectors.
        total = Counter()
        for vec in vectors:
            total.update(vec)
        return [sum(x * total[k] for k, x in v.items()) / norm
                for v, norm in zip(vectors, norms)]

    edges = [[] for _ in clauses]
    for i, v in enumerate(vectors):
        for j in range(i):
            dot = sum(v[k] * vectors[j][k] for k in v.keys() & vectors[j].keys())
            if dot:
                weight = dot / (norms[i] * norms[j])
                edges[i].append((j, weight))
                edges[j].append((i, weight))
    degrees = [sum(w for _, w in links) for links in edges]
    scores = [1.0] * n
    for _ in range(20):
        updated = [0.15 + 0.85 * sum(scores[j] * w / degrees[j] for j, w in links)
                   for links in edges]
        if max(abs(a-b) for a, b in zip(updated, scores)) < 1e-6:
            break
        scores = updated
    return scores


def extract_title(abstract, method="first"):
    text = " ".join(abstract.split())
    clauses = [INTRO.sub("", s.strip()).strip() for s in BOUNDARY.split(text)]
    choices = [s for s in clauses if len(s) >= 8 and normalize(s[:40])]
    if not choices:
        return extractive_fallback(text, 40) if len(text) < 8 else text[:40]
    if method == "first" or len(choices) == 1:
        return choices[0][:40]
    scores = rank(choices, method)
    return choices[max(range(len(scores)), key=scores.__getitem__)][:40]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/test.jsonl"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--method", choices=(*METHODS, "all"), default="first")
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    validate_ids(rows)
    labeled = "title" in rows[0]
    if any(("title" in row) != labeled for row in rows):
        parser.error("mixed labeled and unlabeled records")
    out = args.output or Path("outputs/preds" if labeled else "submissions")
    log, _ = setup_logging("baseline_" + args.input.stem)
    log.info("input=%s n=%d CPU", args.input, len(rows))
    for method in METHODS if args.method == "all" else [args.method]:
        start = time.perf_counter()
        preds = [extract_title(row["abstract"], method) for row in rows]
        name = "baseline_" + method
        if labeled:
            directory = out / name
            refs = [row["title"] for row in rows]
            metrics = {"rouge_l_f1": corpus_rouge_l(preds, refs), "n": len(rows),
                       "mean_pred_len": sum(map(len, preds)) / len(rows)}
            write_jsonl(({"id": row["id"], "pred": p, "title": row["title"]}
                         for row, p in zip(rows, preds)), directory / "preds.jsonl")
            (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            log.info("%s %s", name, metrics)
        else:
            out.mkdir(parents=True, exist_ok=True)
            with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "title"])
                writer.writerows((r["id"], p) for r, p in zip(rows, preds))
        log.info("%s elapsed=%.2fs output=%s", name, time.perf_counter() - start, out)


if __name__ == "__main__":
    main()
