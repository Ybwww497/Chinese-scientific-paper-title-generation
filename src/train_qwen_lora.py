"""Stage 1: LoRA instruction tuning of Qwen2.5-Instruct (abstract -> title). Owner: A.

Only LoRA parameters are trained (full-parameter fine-tuning of LLMs is forbidden by the assignment);
the log prints the trainable / total parameter ratio as evidence.

    python src/train_qwen_lora.py --config configs/qwen_lora.yaml
    python src/train_qwen_lora.py --config configs/qwen_lora.yaml --set max_train_samples=500 --set run_name=debug
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import common  # noqa: F401  -- first: sets HF env vars (telemetry off) before HF libraries load
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments)

from common import (ResourceTimer, log_config, log_environment, model_path, parse_args_with_config,
                    read_jsonl, resolve, set_seed, setup_logging)
from prompts import build_messages, truncate_abstract

IGNORE = -100


class TitleSFTDataset(Dataset):
    """Tokenizes prompt + title; loss is computed on the title (assistant turn) only."""

    def __init__(self, rows, tokenizer, max_source_tokens: int, max_target_tokens: int):
        self.items = []
        skipped = 0
        for r in rows:
            abstract = truncate_abstract(r["abstract"], tokenizer, max_source_tokens)
            title = tokenizer.decode(
                tokenizer(r["title"], add_special_tokens=False)["input_ids"][:max_target_tokens],
                skip_special_tokens=True)
            msgs = build_messages(abstract)
            prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            full = tokenizer.apply_chat_template(
                msgs + [{"role": "assistant", "content": title}], tokenize=False)
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
            if f_ids[:len(p_ids)] != p_ids or len(f_ids) <= len(p_ids):
                skipped += 1  # template mismatch: should not happen with Qwen chat templates
                continue
            labels = [IGNORE] * len(p_ids) + f_ids[len(p_ids):]
            self.items.append({"input_ids": f_ids, "labels": labels})
        self.skipped = skipped

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


@dataclass
class PadCollator:
    pad_id: int

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids, labels, mask = [], [], []
        for b in batch:
            pad = n - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [IGNORE] * pad)
            mask.append([1] * len(b["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(mask)}


class LogCallback(TrainerCallback):
    """Send Trainer's loss / lr logs into our log file."""

    def __init__(self, logger):
        self.logger = logger

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.logger.info("step %d | %s", state.global_step,
                             " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                      for k, v in logs.items()))


def main():
    cfg = parse_args_with_config("LoRA fine-tuning of Qwen2.5-Instruct for title generation")
    run_name = cfg.get("run_name", "qwen_lora")
    logger, _ = setup_logging(run_name)
    log_config(logger, cfg)
    log_environment(logger)
    set_seed(cfg["seed"])

    out_dir = resolve(cfg["output_dir"]) / run_name
    tokenizer = AutoTokenizer.from_pretrained(model_path(cfg["base_model"]))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = read_jsonl(resolve(cfg["train_file"]))
    if cfg.get("max_train_samples"):
        rows = rows[: int(cfg["max_train_samples"])]
    with ResourceTimer(logger, "tokenize"):
        train_ds = TitleSFTDataset(rows, tokenizer, cfg["max_source_tokens"], cfg["max_target_tokens"])
    lens = sorted(len(x["input_ids"]) for x in train_ds.items)
    logger.info("train samples: %d (skipped %d) | seq len median %d, p95 %d, max %d",
                len(train_ds), train_ds.skipped, lens[len(lens) // 2], lens[int(len(lens) * 0.95)], lens[-1])

    model = AutoModelForCausalLM.from_pretrained(
        model_path(cfg["base_model"]), dtype=torch.bfloat16, attn_implementation=cfg.get("attn_implementation", "sdpa"))
    if cfg.get("activation_checkpointing"):
        model.enable_input_require_grads()  # needed for checkpointing with a frozen base + LoRA
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                      target_modules=cfg["lora_target_modules"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info("trainable params: %s / %s (%.3f%%) -- LoRA only, base model frozen",
                f"{trainable:,}", f"{total:,}", 100 * trainable / total)

    steps_per_epoch = math.ceil(len(train_ds) / (cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]))
    logger.info("optimizer steps: %d per epoch x %s epochs", steps_per_epoch, cfg["num_train_epochs"])

    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        num_train_epochs=cfg["num_train_epochs"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_steps=cfg.get("warmup_ratio", 0.03),  # float in [0,1) = ratio of total steps
        weight_decay=cfg.get("weight_decay", 0.0),
        bf16=cfg.get("bf16", True),
        activation_checkpointing=bool(cfg.get("activation_checkpointing")),
        logging_steps=cfg.get("logging_steps", 20),
        save_strategy=cfg.get("save_strategy", "epoch"),
        save_steps=cfg.get("save_steps", 500),
        save_total_limit=cfg.get("save_total_limit", 2),
        report_to="none",
        seed=cfg["seed"],
        remove_unused_columns=False,
        dataloader_num_workers=cfg.get("dataloader_num_workers", 2),
        train_sampling_strategy=cfg.get("train_sampling_strategy", "group_by_length"),
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      data_collator=PadCollator(tokenizer.pad_token_id), callbacks=[LogCallback(logger)])

    with ResourceTimer(logger, "train"):
        trainer.train(resume_from_checkpoint=cfg.get("resume_from_checkpoint"))

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    logger.info("saved LoRA adapter to %s", adapter_dir)
    logger.info("next: python src/infer_vllm.py --config configs/infer_val.yaml --set adapter=%s", adapter_dir)


if __name__ == "__main__":
    main()
