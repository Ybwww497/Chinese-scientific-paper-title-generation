#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/hf_cache" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
model=models/Qwen2.5-3B-Instruct
run=qwen3b_lora_v1
args=()
case "${1:-}" in
  train|resume)
    if [[ $1 == resume ]]; then
      checkpoint=${2:?Provide a checkpoint directory}
      test -f "$checkpoint/trainer_state.json"
      args+=(--set resume_from_checkpoint="$checkpoint")
    elif [[ -e outputs/$run ]]; then
      echo "Existing training output. Use resume or a fresh workspace." >&2
      exit 1
    fi
    exec python src/train_qwen_lora.py --config configs/qwen_lora.yaml \
      --set base_model="$model" --set train_file=data/processed/train_sft.jsonl \
      --set max_train_samples=280905 --set num_train_epochs=1 --set save_strategy=steps \
      --set per_device_train_batch_size=4 --set gradient_accumulation_steps=4 \
      --set run_name="$run" "${args[@]}"
    ;;
  val) name=val_v1_clean ;;
  smoke|full)
    name=pref_candidates
    args+=(--set input_file=data/processed/pref_pool_clean.jsonl --set n=8
           --set temperature=0.8 --set top_p=0.95)
    if [[ $1 == smoke ]]; then
      name=pref_candidates_200
      args+=(--set max_samples=200)
    fi
    ;;
  *) echo "Usage: bash scripts/v1.sh train|resume CHECKPOINT|val|smoke|full" >&2; exit 2 ;;
esac
if [[ -e outputs/preds/$name/preds.jsonl ]]; then
  echo "Predictions already exist for $name" >&2
  exit 1
fi
exec python src/infer_vllm.py --config configs/infer_val.yaml --set base_model="$model" \
  --set adapter="outputs/$run/adapter" --set run_name="$name" "${args[@]}"
