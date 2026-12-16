"""Batch inference: zero-shot / few-shot / LoRA / DPO-merged models. Owner: A.

- input with "title" (validation set): scores ROUGE-L and writes metrics.json
- input without "title" (test set): writes a Kaggle submission csv when `submission_file` is set
- n > 1 keeps all candidates per sample (C uses these for DPO preference pairs)

Backends:
  vllm : fast, sampling / greedy; needs Linux + CUDA (the lab 4090 container)
  hf   : plain transformers generate; supports beam search, length_penalty, no_repeat_ngram_size;
         also works on Windows / small GPUs for debugging

    python src/infer_vllm.py --config configs/infer_val.yaml --set adapter=outputs/qwen3b_lora_r16/adapter
    python src/infer_vllm.py --config configs/infer_test.yaml --set adapter=outputs/qwen3b_lora_r16/adapter
"""
from __future__ import annotations

import csv
import json
import random

from metric import corpus_rouge_l, rouge_l
from postprocess import clean_title, extractive_fallback
from common import (ResourceTimer, log_config, log_environment, model_path, parse_args_with_config,
                    read_jsonl, resolve, set_seed, setup_logging, write_jsonl)
from prompts import prompt_text, truncate_abstract


def generate_vllm(cfg, prompts, logger) -> list[list[str]]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    adapter = cfg.get("adapter")
    llm = LLM(model=model_path(cfg["base_model"]), dtype="bfloat16", seed=cfg["seed"],
              gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.85),
              kv_cache_memory_bytes=cfg.get("kv_cache_memory_bytes"),
              max_model_len=cfg.get("max_model_len", 2048),
              enforce_eager=cfg.get("enforce_eager", False),
              **{k: cfg[k] for k in ("max_num_seqs", "max_num_batched_tokens") if k in cfg},
              enable_lora=bool(adapter), max_lora_rank=cfg.get("max_lora_rank", 64))
    sp = SamplingParams(n=cfg.get("n", 1), temperature=cfg.get("temperature", 0.0),
                        top_p=cfg.get("top_p", 1.0), max_tokens=cfg.get("max_new_tokens", 64),
                        repetition_penalty=cfg.get("repetition_penalty", 1.0), seed=cfg["seed"])
    lora_req = LoRARequest("adapter", 1, model_path(adapter)) if adapter else None
    logger.info("vllm sampling params: %s | lora: %s", sp, lora_req)
    outs = llm.generate(prompts, sp, lora_request=lora_req)
    return [[o.text for o in out.outputs] for out in outs]


def generate_hf(cfg, prompts, tokenizer, logger) -> list[list[str]]:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_path(cfg["base_model"]), dtype=torch.bfloat16,
                                                 device_map="auto")
    if cfg.get("adapter"):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, model_path(cfg["adapter"]))
    model.eval()
    tokenizer.padding_side = "left"
    n = cfg.get("n", 1)
    beams = cfg.get("num_beams", 1)
    gen_kwargs = dict(max_new_tokens=cfg.get("max_new_tokens", 64), num_return_sequences=n,
                      repetition_penalty=cfg.get("repetition_penalty", 1.0),
                      pad_token_id=tokenizer.pad_token_id)
    if cfg.get("temperature", 0.0) > 0:
        gen_kwargs.update(do_sample=True, temperature=cfg["temperature"], top_p=cfg.get("top_p", 1.0))
    else:
        gen_kwargs.update(do_sample=False, num_beams=max(beams, n))
        if beams > 1:
            gen_kwargs["length_penalty"] = cfg.get("length_penalty", 1.0)
    if cfg.get("no_repeat_ngram_size"):
        gen_kwargs["no_repeat_ngram_size"] = cfg["no_repeat_ngram_size"]
    logger.info("hf generate kwargs: %s", gen_kwargs)

    bs = cfg.get("batch_size", 16)
    results = []
    for i in range(0, len(prompts), bs):
        batch = tokenizer(prompts[i:i + bs], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**batch, **gen_kwargs)
        texts = tokenizer.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        results.extend(texts[j:j + n] for j in range(0, len(texts), n))
        if (i // bs) % 20 == 0:
            logger.info("generated %d / %d", min(i + bs, len(prompts)), len(prompts))
    return results


def select(cands: list[str], how: str, rouge_l) -> str:
    """Pick the final title. 'mbr' = candidate with highest mean ROUGE-L against the others."""
    cands = [c for c in cands if c] or [""]
    if how == "mbr" and len(cands) > 2:
        return max(cands, key=lambda c: sum(rouge_l(c, o) for o in cands if o is not c))
    return cands[0]


def write_submission(rows, preds, path, logger):
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids), "duplicate ids in input"
    assert all(p.strip() for p in preds), "empty title in submission"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(["id", "title"])
        for i, p in zip(ids, preds):
            w.writerow([i, p.replace("\n", " ").replace("\r", " ")])
    logger.info("wrote submission (%d rows) to %s -- run check_submission.py before uploading", len(ids), path)


def main():
    cfg = parse_args_with_config("Batch title generation")
    run_name = cfg.get("run_name", "infer")
    logger, _ = setup_logging(run_name)
    log_config(logger, cfg)
    log_environment(logger)
    set_seed(cfg["seed"])
    metric_src = "metric.py"
    logger.info("metric from %s | postprocess from postprocess.py", metric_src)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path(cfg.get("adapter") or cfg["base_model"]))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = read_jsonl(resolve(cfg["input_file"]))
    if cfg.get("max_samples"):
        rows = rows[: int(cfg["max_samples"])]
    few_shots = None
    if cfg.get("few_shot_k"):
        pool = read_jsonl(resolve(cfg["few_shot_file"]))
        few_shots = random.Random(cfg["seed"]).sample(pool, int(cfg["few_shot_k"]))
        few_shots = [{"abstract": truncate_abstract(e["abstract"], tokenizer, 256), "title": e["title"]}
                     for e in few_shots]
        logger.info("few-shot examples: %s", [e["title"] for e in few_shots])
    prompts = [prompt_text(tokenizer, truncate_abstract(r["abstract"], tokenizer, cfg["max_source_tokens"]),
                           few_shots) for r in rows]
    logger.info("samples: %d | example prompt:\n%s", len(rows), prompts[0])

    with ResourceTimer(logger, f"generate ({cfg.get('backend', 'vllm')})"):
        if cfg.get("backend", "vllm") == "vllm":
            raw = generate_vllm(cfg, prompts, logger)
        else:
            raw = generate_hf(cfg, prompts, tokenizer, logger)

    preds, out_rows, n_fallback = [], [], 0
    for r, cands in zip(rows, raw):
        cleaned = [clean_title(c) for c in cands]
        pred = select(cleaned, cfg.get("select", "first"), rouge_l)
        if not pred:
            pred, n_fallback = extractive_fallback(r["abstract"]), n_fallback + 1
        preds.append(pred)
        out_rows.append({"id": r["id"], "pred": pred, "candidates": cleaned, "raw_candidates": cands,
                         **({"title": r["title"]} if "title" in r else {})})
    logger.info("empty outputs replaced by extractive fallback: %d", n_fallback)

    out_dir = resolve(cfg["output_dir"]) / run_name
    write_jsonl(out_rows, out_dir / "preds.jsonl")
    logger.info("wrote predictions to %s", out_dir / "preds.jsonl")

    if all("title" in r for r in rows):
        refs = [r["title"] for r in rows]
        score = corpus_rouge_l(preds, refs)
        lens = [len(p) for p in preds]
        metrics = {"rouge_l_f1": score, "n": len(rows), "mean_pred_len": sum(lens) / len(lens),
                   "mean_ref_len": sum(len(t) for t in refs) / len(refs), "fallback": n_fallback,
                   "metric_source": metric_src}
        (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("VALIDATION ROUGE-L F1 = %.4f | %s", score, metrics)
        for r, p in list(zip(rows, preds))[:10]:
            logger.info("ref: %s | pred: %s | rouge-l %.3f", r["title"], p, rouge_l(p, r["title"]))

    if cfg.get("submission_file"):
        write_submission(rows, preds, resolve(cfg["submission_file"]), logger)


if __name__ == "__main__":
    main()
