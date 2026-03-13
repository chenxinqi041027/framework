#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/data2/xqchen/framework"
PYTHON_BIN="/data2/xqchen/anaconda3/envs/qwen3_env/bin/python"

cd "$ROOT_DIR/src/finetune"

# 1) Finetune LoRA
"$PYTHON_BIN" finetune_qwen3_emotion_lora.py \
  --data-path /data2/xqchen/framework/data/en_data_version7.json \
  --model-path /data2/xqchen/models/Qwen3-8B \
  --output-root /data2/xqchen/framework/finetuned_model \
  --num-train-epochs 2 \
  --learning-rate 5e-5 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --r 64 \
  --lora-alpha 128 \
  --lora-dropout 0.05 \
  --bf16

# 2) Pick the newest adapter directory and evaluate
LATEST_ADAPTER=$(ls -1dt /data2/xqchen/framework/finetuned_model/qwen3-8b_lora_* | head -n 1)
echo "Using adapter: ${LATEST_ADAPTER}"

"$PYTHON_BIN" eval_qwen3_emotion_lora.py \
  --lora-path "${LATEST_ADAPTER}" \
  --base-model-path /data2/xqchen/models/Qwen3-8B \
  --data-path /data2/xqchen/framework/data/en_data_version7.json \
  --output-dir /data2/xqchen/framework/output \
  --log-dir /data2/xqchen/framework/log \
  --batch-size 8 \
  --history-turns 6
