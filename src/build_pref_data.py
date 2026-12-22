"""Build DPO preference pairs from Qwen candidate generations.

The candidate file is produced by src/infer_vllm.py with n > 1. Candidates are
scored against the true title from the training pool using the shared
character-level ROUGE-L metric. Only pairs with a configurable score gap are
written, and the output contains the exact interface expected by train_dpo.py.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter

from common import (
    log_config,
    log_environment,
    parse_args_with_config,
    read_jsonl,
    resolve,
    set_seed,
    setup_logging,
    write_jsonl,
)
from metric import rouge_l
from postprocess import clean_title


def _unique_titles(candidates):
    result = []
    seen = set()
    for candidate in candidates or []:
        title = clean_title(str(candidate))
        if title and title not in seen:
            result.append(title)
            seen.add(title)
    return result


def main():
    cfg = parse_args_with_config("Build DPO preference pairs from generated title candidates")
    run_name = cfg.get("run_name", "build_pref_data")
    logger, _ = setup_logging(run_name)
    log_config(logger, cfg)
    log_environment(logger)
    set_seed(int(cfg.get("seed", 42)))

    candidate_rows = read_jsonl(resolve(cfg["candidate_file"]))
    reference_rows = read_jsonl(resolve(cfg["reference_file"]))
    references = {str(row["id"]): row for row in reference_rows}
    if len(references) != len(reference_rows):
        raise ValueError("reference_file contains duplicate ids")

    if cfg.get("require_full_pool") and not references:
        raise ValueError("Empty preference pool")
    min_gap = float(cfg.get("min_score_gap", 0.05))
    min_candidates = int(cfg.get("min_candidates", 2))
    max_pairs = cfg.get("max_pairs")
    if max_pairs is not None:
        max_pairs = int(max_pairs)

    pairs = []
    counts = Counter()
    gaps = []
    chosen_scores = []
    rejected_scores = []
    seen_ids = set()
    missing_references = []
    for row in candidate_rows:
        row_id = str(row.get("id", ""))
        if row_id in seen_ids:
            counts["duplicate_candidate_id"] += 1
            continue
        seen_ids.add(row_id)
        reference = references.get(row_id)
        if reference is None:
            missing_references.append(row_id)
            continue
        if "title" in row and row["title"] != reference["title"]:
            raise ValueError(f"Candidate/reference title mismatch for {row_id}")
        candidates = _unique_titles(row.get("candidates", []))
        if len(candidates) < min_candidates:
            counts["too_few_candidates"] += 1
            continue
        reference_title = reference.get("title", "")
        if not reference_title:
            counts["empty_reference"] += 1
            continue
        scored = [(rouge_l(candidate, reference_title), index, candidate)
                  for index, candidate in enumerate(candidates)]
        chosen_score, _, chosen = max(scored, key=lambda item: (item[0], -item[1]))
        rejected_score, _, rejected = min(scored, key=lambda item: (item[0], item[1]))
        gap = chosen_score - rejected_score
        if chosen == rejected or gap < min_gap:
            counts["gap_too_small"] += 1
            continue
        pairs.append({
            "id": reference["id"],
            "abstract": reference["abstract"],
            "chosen": chosen,
            "rejected": rejected,
        })
        gaps.append(gap)
        chosen_scores.append(chosen_score)
        rejected_scores.append(rejected_score)
        counts["kept"] += 1
        if max_pairs is not None and len(pairs) >= max_pairs:
            break

    uncovered = references.keys() - seen_ids
    if cfg.get("require_full_pool") and max_pairs is None and uncovered:
        raise ValueError(f"Missing candidates for {len(uncovered)} clean pool ids")
    if missing_references:
        logger.warning("candidate ids missing from reference file: %d", len(missing_references))
    if not pairs:
        raise ValueError("no preference pairs survived filtering")

    output_file = resolve(cfg["output_file"])
    write_jsonl(pairs, output_file)
    stats = {
        "candidate_rows": len(candidate_rows),
        "reference_rows": len(reference_rows),
        "outside_pool": len(missing_references),
        "unseen_pool_ids": len(uncovered),
        "written_pairs": len(pairs),
        "min_score_gap": min_gap,
        "min_candidates": min_candidates,
        "mean_gap": statistics.fmean(gaps),
        "mean_chosen_rouge_l": statistics.fmean(chosen_scores),
        "mean_rejected_rouge_l": statistics.fmean(rejected_scores),
        "counts": dict(counts),
        "output_file": str(output_file),
    }
    stats_file = output_file.with_suffix(".stats.json")
    stats_file.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("preference pairs written: %d | %s", len(pairs), stats)


if __name__ == "__main__":
    main()
