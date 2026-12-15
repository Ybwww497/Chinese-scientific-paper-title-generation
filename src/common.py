"""Shared helpers: config loading, logging to logs/, seeding, jsonl IO, resource reporting."""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# no usage telemetry to HuggingFace (TRL / hub send it by default)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


# ---------------------------------------------------------------- config

def parse_args_with_config(description: str) -> dict:
    """`--config a.yaml --set key=value --set other=1` -> dict.

    Values given with --set are parsed as YAML, so numbers/bools/lists keep their types.
    """
    import yaml

    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", required=True, help="YAML config file")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, may be repeated")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for item in args.set:
        if "=" not in item:
            ap.error(f"--set expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        cfg[k.strip()] = yaml.safe_load(v)
    cfg["_config_path"] = args.config
    return cfg


def resolve(path: str | os.PathLike | None) -> Path | None:
    """Relative paths in configs are relative to the repo root."""
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def model_path(name_or_path: str) -> str:
    """A local directory (relative to repo root or absolute) if it exists, else a HuggingFace model id."""
    p = resolve(name_or_path)
    return str(p) if p is not None and p.exists() else name_or_path


# ---------------------------------------------------------------- logging

class RelativePathFormatter(logging.Formatter):
    """Write paths inside the repo as relative ones: logs are committed to a public repo."""

    def format(self, record: logging.LogRecord) -> str:
        return super().format(record).replace(str(REPO_ROOT) + os.sep, "")


def setup_logging(run_name: str) -> tuple[logging.Logger, Path]:
    """Log to stdout and to logs/<YYYYMMDD_HHMM>_<run_name>.log (the assignment requires run logs)."""
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"{datetime.now():%Y%m%d_%H%M}_{run_name}.log"
    fmt = RelativePathFormatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding="utf-8")):
        h.setFormatter(fmt)
        root.addHandler(h)
    logger = logging.getLogger(run_name)
    logger.info("log file: %s", log_path)
    return logger, log_path


def log_config(logger: logging.Logger, cfg: dict) -> None:
    import yaml

    logger.info("config:\n%s", yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))


def log_environment(logger: logging.Logger) -> None:
    """Record hardware / library versions for the report's '训练与推理资源' section."""
    logger.info("python %s | %s", platform.python_version(), platform.platform())
    try:
        import torch
        logger.info("torch %s | cuda available: %s", torch.__version__, torch.cuda.is_available())
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                logger.info("gpu %d: %s | %.1f GB", i, p.name, p.total_memory / 1024**3)
    except ImportError:
        logger.info("torch not installed")
    for mod in ("transformers", "peft", "trl", "vllm", "datasets", "accelerate"):
        try:
            m = __import__(mod)
            logger.info("%s %s", mod, getattr(m, "__version__", "?"))
        except Exception:  # noqa: BLE001 - optional libraries
            pass


class ResourceTimer:
    """Context manager logging wall time and peak GPU memory of a stage."""

    def __init__(self, logger: logging.Logger, stage: str):
        self.logger, self.stage = logger, stage

    def __enter__(self):
        self.t0 = time.time()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        return self

    def __exit__(self, *exc):
        minutes = (time.time() - self.t0) / 60
        peak = ""
        try:
            import torch
            if torch.cuda.is_available():
                peak = f" | peak gpu memory (torch): {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB"
        except ImportError:
            pass
        self.logger.info("[%s] wall time: %.1f min%s", self.stage, minutes, peak)
        return False


# ---------------------------------------------------------------- misc

def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
