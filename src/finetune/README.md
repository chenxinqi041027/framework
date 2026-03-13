# Qwen3-8B LoRA Finetune (Emotion)

This folder contains a LoRA finetuning + evaluation pipeline for:

- Base model: `/data2/xqchen/models/Qwen3-8B`
- Data: `/data2/xqchen/framework/data/en_data_version7.json`
- LoRA output: `/data2/xqchen/framework/finetuned_model`
- Eval output: `/data2/xqchen/framework/output`
- Eval log: `/data2/xqchen/framework/log`

## Files

- `finetune_qwen3_emotion_lora.py`: train LoRA adapter.
- `eval_qwen3_emotion_lora.py`: load base model + LoRA adapter and evaluate using the same metric logic as emotion scripts.
- `run_finetune_eval.sh`: one-click runner (train then evaluate latest adapter).
- `requirements.txt`: suggested dependencies.

## Install

```bash
cd /data2/xqchen/framework/src/finetune
/data2/xqchen/anaconda3/envs/qwen3_env/bin/pip install -r requirements.txt
```

## Finetune

```bash
cd /data2/xqchen/framework/src/finetune
/data2/xqchen/anaconda3/envs/qwen3_env/bin/python finetune_qwen3_emotion_lora.py \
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
```

The adapter directory name includes key hyperparameters, for example:

`qwen3-8b_lora_r64_a128_d0.05_lr5e-05_ep2.0_bs1_ga8_ml1536_ht6_YYYYMMDD_HHMMSS`

## Evaluate LoRA

```bash
cd /data2/xqchen/framework/src/finetune
/data2/xqchen/anaconda3/envs/qwen3_env/bin/python eval_qwen3_emotion_lora.py \
  --lora-path /data2/xqchen/framework/finetuned_model/<YOUR_ADAPTER_DIR> \
  --base-model-path /data2/xqchen/models/Qwen3-8B \
  --data-path /data2/xqchen/framework/data/en_data_version7.json \
  --batch-size 8 \
  --history-turns 6
```
