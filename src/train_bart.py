"""Stage C: fine-tune a Chinese BART baseline for abstract-to-title generation.

The BART model is an encoder-decoder comparison model. It consumes the raw
abstract and generates the title. Validation uses the project's character-level
ROUGE-L implementation and the shared title post-processing.
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("USE_HUB_KERNELS", "0")

import common  # noqa: F401  -- configure shared environment before HF imports
import numpy as np
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
)

from common import (
    ResourceTimer,
    log_config,
    log_environment,
    model_path,
    parse_args_with_config,
    read_jsonl,
    resolve,
    set_seed,
    setup_logging,
    write_jsonl,
)
from metric import corpus_rouge_l
from postprocess import clean_title


class TitleSeq2SeqDataset(Dataset):
    """Tokenized abstract-title pairs for encoder-decoder training."""

    def __init__(self, rows, tokenizer, max_source_tokens: int, max_target_tokens: int, source_prefix: str = ""):
        self.rows = []
        skipped = 0
        for row in rows:
            abstract = str(row.get("abstract", "")).strip()
            title = clean_title(str(row.get("title", "")))
            if not abstract or not title:
                skipped += 1
                continue
            encoded = tokenizer(
                source_prefix + abstract,
                max_length=max_source_tokens,
                truncation=True,
                add_special_tokens=True,
            )
            labels = tokenizer(
                text_target=title,
                max_length=max_target_tokens,
                truncation=True,
                add_special_tokens=True,
            )["input_ids"]
            self.rows.append({
                "id": row.get("id"),
                "abstract": abstract,
                "title": title,
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "labels": labels,
            })
        self.skipped = skipped

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        item = self.rows[index]
        return {key: item[key] for key in ("input_ids", "attention_mask", "labels")}


class LogCallback(TrainerCallback):
    def __init__(self, logger):
        self.logger = logger

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            fields = []
            for key, value in logs.items():
                fields.append(f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={value}")
            self.logger.info("step %d | %s", state.global_step, " ".join(fields))


def _prediction_ids(predictions):
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    return np.asarray(predictions)


def _decode_predictions(tokenizer, predictions, labels):
    prediction_ids = _prediction_ids(predictions)
    if prediction_ids.ndim == 3:
        prediction_ids = prediction_ids.argmax(axis=-1)
    prediction_ids = np.asarray(prediction_ids, dtype=np.int64)
    prediction_ids = np.where(
        (prediction_ids < 0) | (prediction_ids >= tokenizer.vocab_size),
        tokenizer.pad_token_id,
        prediction_ids,
    )
    label_ids = np.asarray(labels, dtype=np.int64).copy()
    label_ids[label_ids < 0] = tokenizer.pad_token_id
    decoded_predictions = [clean_title(text) for text in tokenizer.batch_decode(
        prediction_ids, skip_special_tokens=True
    )]
    decoded_labels = [clean_title(text) for text in tokenizer.batch_decode(
        label_ids, skip_special_tokens=True
    )]
    return decoded_predictions, decoded_labels


def main():
    cfg = parse_args_with_config("Fine-tune Chinese BART for scientific paper title generation")
    run_name = cfg.get("run_name", "bart_base_chinese")
    logger, _ = setup_logging(run_name)
    log_config(logger, cfg)
    log_environment(logger)
    set_seed(cfg["seed"])

    out_dir = resolve(cfg["output_dir"]) / run_name
    model_name = model_path(cfg["base_model"])
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = read_jsonl(resolve(cfg["train_file"]))
    val_rows = read_jsonl(resolve(cfg["val_file"]))
    if cfg.get("max_train_samples") is not None:
        train_rows = train_rows[: int(cfg["max_train_samples"])]
    if cfg.get("max_val_samples") is not None:
        val_rows = val_rows[: int(cfg["max_val_samples"])]

    with ResourceTimer(logger, "tokenize"):
        train_ds = TitleSeq2SeqDataset(
            train_rows,
            tokenizer,
            int(cfg["max_source_tokens"]),
            int(cfg["max_target_tokens"]),
            cfg.get("source_prefix", ""),
        )
        val_ds = TitleSeq2SeqDataset(
            val_rows,
            tokenizer,
            int(cfg["max_source_tokens"]),
            int(cfg["max_target_tokens"]),
            cfg.get("source_prefix", ""),
        )
    if not train_ds or not val_ds:
        raise ValueError("tokenized train or validation dataset is empty")
    logger.info(
        "train samples: %d (skipped %d) | validation samples: %d (skipped %d)",
        len(train_ds), train_ds.skipped, len(val_ds), val_ds.skipped,
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.config.use_cache = not bool(cfg.get("gradient_checkpointing", False))
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if cfg.get("bf16", True) else None,
    )

    def compute_metrics(eval_prediction):
        predictions, labels = _decode_predictions(
            tokenizer, eval_prediction.predictions, eval_prediction.label_ids
        )
        return {"rouge_l_f1": corpus_rouge_l(predictions, labels)}

    steps_per_epoch = max(1, (len(train_ds) + int(cfg["per_device_train_batch_size"]) * int(cfg["gradient_accumulation_steps"]) - 1) // (int(cfg["per_device_train_batch_size"]) * int(cfg["gradient_accumulation_steps"])))
    total_steps = max(1, int(steps_per_epoch * float(cfg["num_train_epochs"])))
    warmup_steps = int(total_steps * float(cfg.get("warmup_ratio", 0.03)))
    args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(cfg["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
        num_train_epochs=float(cfg["num_train_epochs"]),
        learning_rate=float(cfg["learning_rate"]),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_steps=warmup_steps,
        weight_decay=float(cfg.get("weight_decay", 0.0)),
        bf16=bool(cfg.get("bf16", True)),
        fp16=bool(cfg.get("fp16", False)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", False)),
        logging_steps=int(cfg.get("logging_steps", 50)),
        eval_strategy=cfg.get("eval_strategy", "epoch"),
        save_strategy=cfg.get("save_strategy", "epoch"),
        save_total_limit=int(cfg.get("save_total_limit", 2)),
        load_best_model_at_end=bool(cfg.get("load_best_model_at_end", True)),
        metric_for_best_model=cfg.get("metric_for_best_model", "rouge_l_f1"),
        greater_is_better=True,
        predict_with_generate=True,
        generation_max_length=int(cfg.get("generation_max_length", cfg["max_target_tokens"])),
        generation_num_beams=int(cfg.get("generation_num_beams", 4)),
        report_to="none",
        seed=int(cfg["seed"]),
        remove_unused_columns=False,
        dataloader_num_workers=int(cfg.get("dataloader_num_workers", 2)),
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[LogCallback(logger)],
    )

    with ResourceTimer(logger, "train"):
        trainer.train(resume_from_checkpoint=cfg.get("resume_from_checkpoint"))

    model_dir = out_dir / "model"
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(model_dir)
    logger.info("saved BART model to %s", model_dir)

    with ResourceTimer(logger, "validation generation"):
        prediction = trainer.predict(val_ds, metric_key_prefix="test")
    predictions, references = _decode_predictions(
        tokenizer, prediction.predictions, prediction.label_ids
    )
    score = corpus_rouge_l(predictions, references)
    fallback = sum(not bool(prediction.strip()) for prediction in predictions)
    metrics = {
        "rouge_l_f1": score,
        "n": len(predictions),
        "mean_pred_len": sum(len(item) for item in predictions) / max(1, len(predictions)),
        "mean_ref_len": sum(len(item) for item in references) / max(1, len(references)),
        "empty_predictions": fallback,
        "generation_num_beams": int(cfg.get("generation_num_beams", 4)),
        "metric_source": "src/metric.py",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_jsonl(
        [
            {"id": row.get("id"), "pred": pred, "title": ref}
            for row, pred, ref in zip(val_ds.rows, predictions, references)
        ],
        out_dir / "preds.jsonl",
    )
    logger.info("BART VALIDATION ROUGE-L F1 = %.4f | %s", score, metrics)


if __name__ == "__main__":
    main()
