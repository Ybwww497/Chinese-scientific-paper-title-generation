#!/usr/bin/env bash
# Run after preparing the v1 split and validating C's preference pairs.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/hf_cache" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
run=qwen3b_dpo_v1
val=val_3b_dpo_v1
test -s data/pref/pref_pairs.jsonl
test -s outputs/qwen3b_lora_v1/adapter/adapter_model.safetensors
if [[ -e outputs/$run || -e outputs/preds/$val ]]; then
  echo "DPO output already exists" >&2
  exit 1
fi
python src/train_dpo.py --config configs/dpo.yaml \
  --set base_model=models/Qwen2.5-3B-Instruct \
  --set sft_adapter=outputs/qwen3b_lora_v1/adapter --set run_name="$run"
python src/infer_vllm.py --config configs/infer_val.yaml \
  --set base_model="outputs/$run/merged" --set run_name="$val" --set gpu_memory_utilization=0.5
python - <<'PY'
import json
from pathlib import Path
def score(name):
    metrics = json.loads((Path("outputs/preds") / name / "metrics.json").read_text())
    if metrics["n"] != 15837:
        raise ValueError("Incomplete validation")
    return metrics["rouge_l_f1"]
base, dpo = score("val_v1_clean"), score("val_3b_dpo_v1")
print(f"LoRA {base:.6f} DPO {dpo:.6f} delta {dpo-base:+.6f}")
PY
