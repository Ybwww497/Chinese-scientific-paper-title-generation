"""Stage 2: DPO preference optimization on top of the stage-1 LoRA model. Owner: A.

Input: preference pairs built by C (build_pref_data.py), one JSON per line:
    {"id": ..., "abstract": ..., "chosen": "<higher ROUGE-L title>", "rejected": "<lower ROUGE-L title>"}

How the models fit together:
  1. base Qwen + stage-1 LoRA adapter are merged in memory -> the "SFT model"
  2. a NEW LoRA adapter is trained on top of it with DPO; the reference model is the SFT model
     (TRL disables the adapter to get reference log-probs, so no second copy is loaded)
  3. outputs: the DPO adapter, plus a fully merged model (base + SFT + DPO) for vLLM inference

Only LoRA parameters are trained in both stages (no full-parameter fine-tuning).

    python src/train_dpo.py --config configs/dpo.yaml
"""
from __future__ import annotations

import common  # noqa: F401  -- first: sets HF env vars (telemetry off) before HF libraries load
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import DPOConfig, DPOTrainer

from common import (ResourceTimer, log_config, log_environment, model_path, parse_args_with_config,
                    read_jsonl, resolve, set_seed, setup_logging)
from prompts import build_messages, truncate_abstract


class LogCallback(TrainerCallback):
    def __init__(self, logger):
        self.logger = logger

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.logger.info("step %d | %s", state.global_step,
                             " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                      for k, v in logs.items()))


def main():
    cfg = parse_args_with_config("DPO training on top of the LoRA SFT model")
    run_name = cfg.get("run_name", "qwen_dpo")
    logger, _ = setup_logging(run_name)
    log_config(logger, cfg)
    log_environment(logger)
    set_seed(cfg["seed"])  # before creating the model so the new LoRA init is reproducible

    out_dir = resolve(cfg["output_dir"]) / run_name
    tokenizer = AutoTokenizer.from_pretrained(model_path(cfg["base_model"]))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = read_jsonl(resolve(cfg["pref_file"]))
    if cfg.get("clean_pool"):
        from metric import rouge_l
        pool = read_jsonl(resolve(cfg["clean_pool"]))
        by_id = {str(r["id"]): r for r in pool}
        if not pool or len(by_id) != len(pool):
            raise ValueError("Empty clean pool or duplicate IDs")
        seen = set()
        for pair in rows:
            key = str(pair["id"])
            ref = by_id.get(key)
            if not ref or key in seen or ref["abstract"] != pair["abstract"]:
                raise ValueError(f"Duplicate or mismatched preference ID {key}")
            seen.add(key)
            gap = rouge_l(pair["chosen"], ref["title"]) - rouge_l(pair["rejected"], ref["title"])
            if not pair["rejected"] or gap < 0.05:
                raise ValueError(f"Invalid preference gap for {key}")
    rows = [r for r in rows if r.get("chosen") and r.get("rejected") and r["chosen"] != r["rejected"]]
    if cfg.get("max_train_samples"):
        rows = rows[: int(cfg["max_train_samples"])]
    data = [{
        "prompt": build_messages(truncate_abstract(r["abstract"], tokenizer, cfg["max_source_tokens"])),
        "chosen": [{"role": "assistant", "content": r["chosen"]}],
        "rejected": [{"role": "assistant", "content": r["rejected"]}],
    } for r in rows]
    train_ds = Dataset.from_list(data)
    logger.info("preference pairs: %d | example chosen=%r rejected=%r",
                len(train_ds), rows[0]["chosen"], rows[0]["rejected"])

    with ResourceTimer(logger, "load + merge SFT adapter"):
        base = AutoModelForCausalLM.from_pretrained(model_path(cfg["base_model"]), dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(base, model_path(cfg["sft_adapter"])).merge_and_unload()
    if cfg.get("activation_checkpointing"):
        model.enable_input_require_grads()

    peft_config = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                             target_modules=cfg["lora_target_modules"], task_type="CAUSAL_LM")
    args = DPOConfig(
        output_dir=str(out_dir / "checkpoints"),
        beta=cfg["beta"],
        learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        num_train_epochs=cfg["num_train_epochs"],
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_steps=cfg.get("warmup_ratio", 0.1),
        max_length=cfg["max_length"],
        bf16=cfg.get("bf16", True),
        activation_checkpointing=bool(cfg.get("activation_checkpointing")),
        logging_steps=cfg.get("logging_steps", 10),
        save_strategy=cfg.get("save_strategy", "no"),
        report_to="none",
        seed=cfg["seed"],
    )
    trainer = DPOTrainer(model=model, ref_model=None, args=args, train_dataset=train_ds,
                         processing_class=tokenizer, peft_config=peft_config,
                         callbacks=[LogCallback(logger)])
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    logger.info("trainable params: %s / %s (%.3f%%) -- LoRA only",
                f"{trainable:,}", f"{total:,}", 100 * trainable / total)

    with ResourceTimer(logger, "dpo train"):
        trainer.train()

    adapter_dir = out_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    logger.info("saved DPO adapter (applies on top of base+SFT merged weights) to %s", adapter_dir)

    if cfg.get("save_merged", True):
        merged_dir = out_dir / "merged"
        with ResourceTimer(logger, "merge + save"):
            merged = trainer.model.merge_and_unload()
            merged.save_pretrained(merged_dir)
            tokenizer.save_pretrained(merged_dir)
        logger.info("saved merged model (base + SFT + DPO) to %s", merged_dir)
        logger.info("next: python src/infer_vllm.py --config configs/infer_val.yaml "
                    "--set base_model=%s --set adapter=null --set run_name=val_dpo", merged_dir)


if __name__ == "__main__":
    main()
