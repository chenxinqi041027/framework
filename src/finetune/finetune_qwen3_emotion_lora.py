import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


LABELS: List[str] = [
    "Anger",
    "Anxiety",
    "Depression",
    "Fear",
    "Guilty",
    "Happiness",
    "Neutral",
    "Unknown",
    "Sadness",
    "Shame",
]

DEFAULT_DATA_PATH = Path("/data2/xqchen/framework/data/en_data_version7.json")
DEFAULT_MODEL_PATH = Path("/data2/xqchen/models/Qwen3-8B")
DEFAULT_OUTPUT_ROOT = Path("/data2/xqchen/framework/finetuned_model")
# centralized default hyperparameters
DEFAULT_HISTORY_TURNS = 6
DEFAULT_MAX_LENGTH = 1024
DEFAULT_VAL_RATIO = 0.2
DEFAULT_TEST_RATIO = 0.1
DEFAULT_SEED = 42
# 训练几轮，学习率
DEFAULT_NUM_TRAIN_EPOCHS = 2.0
DEFAULT_LEARNING_RATE = 5e-5
DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE = 1
DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE = 1
DEFAULT_GRADIENT_ACCUMULATION_STEPS = 8
DEFAULT_LOGGING_STEPS = 50
DEFAULT_R = 64
DEFAULT_LORA_ALPHA = 128
DEFAULT_LORA_DROPOUT = 0.05
DEFAULT_GRADIENT_CHECKPOINTING = True
DEFAULT_BF16 = True
DEFAULT_FP16 = False
DEFAULT_LIMIT = None
DEFAULT_TEST_GEN_BATCH_SIZE = 8
DEFAULT_TEST_GEN_MAX_NEW_TOKENS = 12


@dataclass
class Sample:
    content: str
    history_text: str
    topic: str
    psychotherapy: str
    background: str
    primary_gold: str


def timestamp() -> str:
    from datetime import datetime

    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def format_history(dialog: Sequence[Dict[str, Any]], end_index: int) -> str:
    lines: List[str] = []
    for idx, turn in enumerate(dialog[: end_index + 1]):
        speaker = turn.get("speaker", "Unknown")
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"{idx}. {speaker}: {content}")
    return "\n".join(lines)


def load_samples(data_path: Path) -> List[Sample]:
    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    samples: List[Sample] = []
    for item in data:
        dialog = item.get("dialog", [])
        for idx, turn in enumerate(dialog):
            if turn.get("speaker") != "Seeker":
                continue

            raw_labels = turn.get("emotional label", []) or []
            labels = [x for x in raw_labels if x in LABELS]
            if not labels:
                continue

            samples.append(
                Sample(
                    content=(turn.get("content") or "").strip(),
                    history_text=format_history(dialog, idx),
                    topic=item.get("topic", ""),
                    psychotherapy=item.get("psychotherapy", ""),
                    background=item.get("background", ""),
                    primary_gold=labels[0],
                )
            )

    return samples


def build_prompt(sample: Sample, history_turns: int) -> str:
    history = "\n".join(sample.history_text.splitlines()[-history_turns:])
    label_text = ", ".join(LABELS)
    return (
        "You are an expert emotion classification model for psychotherapy dialogues.\n"
        "Classify the current Seeker utterance into exactly one emotion label.\n"
        "Choose only one label from this list:\n"
        f"{label_text}\n\n"
        f"Psychotherapy: {sample.psychotherapy or 'Unknown'}\n"
        f"Topic: {sample.topic or 'Unknown'}\n"
        f"Background: {sample.background or 'Unknown'}\n\n"
        "Dialogue history up to the current Seeker utterance:\n"
        f"{history}\n\n"
        f"Current Seeker utterance: {sample.content}\n\n"
        "Emotion label:"
    )


def build_records(samples: Sequence[Sample], history_turns: int) -> List[Dict[str, str]]:
    return [
        {
            "prompt": build_prompt(sample, history_turns=history_turns),
            "target": sample.primary_gold,
        }
        for sample in samples
    ]


def tokenize_function(examples, tokenizer: AutoTokenizer, max_length: int):
    input_ids_list = []
    labels_list = []
    attention_masks = []

    for prompt, target in zip(examples["prompt"], examples["target"]):
        messages = [{"role": "user", "content": prompt}]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
        if tokenizer.eos_token_id is not None:
            target_ids += [tokenizer.eos_token_id]

        reserve = len(target_ids)
        prompt_max = max_length - reserve
        if prompt_max <= 0:
            prompt_ids = []
            target_ids = target_ids[-max_length:]
        else:
            prompt_ids = tokenizer(
                prompt_text,
                truncation=True,
                max_length=prompt_max,
                add_special_tokens=False,
            )["input_ids"]

        input_ids = prompt_ids + target_ids
        if len(input_ids) > max_length:
            input_ids = input_ids[-max_length:]

        labels = [-100] * len(input_ids)
        tlen = len(target_ids)
        if tlen > 0 and input_ids[-tlen:] == target_ids:
            start = len(input_ids) - tlen
            for i in range(start, len(input_ids)):
                labels[i] = input_ids[i]

        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if len(input_ids) < max_length:
            pad_len = max_length - len(input_ids)
            input_ids += [pad_id] * pad_len
            labels += [-100] * pad_len

        attention_mask = [1 if x != pad_id else 0 for x in input_ids]

        input_ids_list.append(input_ids)
        labels_list.append(labels)
        attention_masks.append(attention_mask)

    return {
        "input_ids": input_ids_list,
        "labels": labels_list,
        "attention_mask": attention_masks,
    }


def apply_lora(model, r: int, alpha: int, dropout: float):
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.config.use_cache = False
    return model


class SafeCausalLMTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        labels = inputs["labels"]
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        logits = outputs.logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        return (loss, outputs) if return_outputs else loss


def normalize_label(text: str) -> str:
    lowered = (text or "").strip().lower()
    for label in LABELS:
        if lowered == label.lower():
            return label

    for label in LABELS:
        if label.lower() in lowered:
            return label
    return "Unknown"


def generate_batch_labels(
    model,
    tokenizer: AutoTokenizer,
    prompts: Sequence[str],
    max_new_tokens: int,
) -> List[str]:
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for prompt in prompts
    ]

    inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    prompt_lengths = inputs.attention_mask.sum(dim=1).tolist()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    predictions: List[str] = []
    for i, prompt_len in enumerate(prompt_lengths):
        out_ids = outputs[i][prompt_len:]
        decoded = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
        predictions.append(normalize_label(decoded))
    return predictions


def compute_classification_metrics(gold: Sequence[str], pred: Sequence[str]) -> Dict[str, Any]:
    confusion = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(gold, pred):
        gg = g if g in confusion else "Unknown"
        pp = p if p in confusion[gg] else "Unknown"
        confusion[gg][pp] += 1

    total = len(gold)
    accuracy = sum(confusion[l][l] for l in LABELS) / total if total else 0.0

    per_class: Dict[str, Dict[str, float]] = {}
    macro_f1 = 0.0
    weighted_f1 = 0.0
    supports = 0

    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[g][label] for g in LABELS if g != label)
        fn = sum(confusion[label][p] for p in LABELS if p != label)
        support = sum(confusion[label].values())

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        macro_f1 += f1
        weighted_f1 += f1 * support
        supports += support

    macro_f1 = macro_f1 / len(LABELS) if LABELS else 0.0
    weighted_f1 = weighted_f1 / supports if supports else 0.0

    return {
        "sample_count": total,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA finetuning for framework emotion classification")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--history-turns", type=int, default=DEFAULT_HISTORY_TURNS)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-train-epochs", type=float, default=DEFAULT_NUM_TRAIN_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--per-device-train-batch-size", type=int, default=DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=DEFAULT_GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--logging-steps", type=int, default=DEFAULT_LOGGING_STEPS)
    parser.add_argument("--r", type=int, default=DEFAULT_R)
    parser.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    parser.add_argument("--lora-dropout", type=float, default=DEFAULT_LORA_DROPOUT)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=DEFAULT_GRADIENT_CHECKPOINTING)
    parser.add_argument("--bf16", action="store_true", default=DEFAULT_BF16)
    parser.add_argument("--fp16", action="store_true", default=DEFAULT_FP16)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--test-gen-batch-size", type=int, default=DEFAULT_TEST_GEN_BATCH_SIZE)
    parser.add_argument("--test-gen-max-new-tokens", type=int, default=DEFAULT_TEST_GEN_MAX_NEW_TOKENS)
    return parser.parse_args()


def build_run_name(args: argparse.Namespace) -> str:
    return (
        f"qwen3-8b_lora"
        f"_r{args.r}"
        f"_a{args.lora_alpha}"
        f"_d{args.lora_dropout}"
        f"_lr{args.learning_rate}"
        f"_ep{args.num_train_epochs}"
        f"_bs{args.per_device_train_batch_size}"
        f"_ga{args.gradient_accumulation_steps}"
        f"_ml{args.max_length}"
        f"_ht{args.history_turns}"
        f"_{timestamp()}"
    )


def main() -> None:
    args = parse_args()
    run_name = build_run_name(args)
    output_dir = args.output_root / run_name
    ensure_dir(output_dir)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "train.log", mode="w", encoding="utf-8"),
        ],
    )
    logger = logging.getLogger(__name__)

    logger.info("Loading samples from %s", args.data_path)
    samples = load_samples(args.data_path)
    if args.limit is not None:
        samples = samples[: args.limit]
    if len(samples) < 20:
        raise ValueError(f"Too few samples for finetuning: {len(samples)}")

    if not (0.0 < args.val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {args.val_ratio}")
    if not (0.0 < args.test_ratio < 1.0):
        raise ValueError(f"test_ratio must be in (0, 1), got {args.test_ratio}")
    if args.val_ratio + args.test_ratio >= 1.0:
        raise ValueError(
            "val_ratio + test_ratio must be < 1.0, "
            f"got {args.val_ratio + args.test_ratio:.4f}"
        )

    records = build_records(samples, history_turns=args.history_turns)
    dataset = Dataset.from_list(records)

    holdout_ratio = args.val_ratio + args.test_ratio
    split_train_holdout = dataset.train_test_split(
        test_size=holdout_ratio,
        seed=args.seed,
        shuffle=True,
    )
    train_ds = split_train_holdout["train"]
    holdout_ds = split_train_holdout["test"]

    val_fraction_in_holdout = args.val_ratio / holdout_ratio
    split_val_test = holdout_ds.train_test_split(
        test_size=(1.0 - val_fraction_in_holdout),
        seed=args.seed,
        shuffle=True,
    )
    eval_ds = split_val_test["train"]
    test_ds = split_val_test["test"]

    logger.info(
        "Train size: %d | Val size: %d | Test size: %d",
        len(train_ds),
        len(eval_ds),
        len(test_ds),
    )
    if torch.cuda.device_count() > 1:
        logger.warning(
            "Detected %d visible GPUs. Trainer will use DataParallel in this launch mode, "
            "which may significantly increase memory usage. If OOM persists, run with "
            "CUDA_VISIBLE_DEVICES=0 for single-GPU training.",
            torch.cuda.device_count(),
        )

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.bf16:
        model_dtype = torch.bfloat16
    elif args.fp16:
        model_dtype = torch.float16
    else:
        model_dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        torch_dtype=model_dtype,
        device_map=None,
    )
    model = apply_lora(model, r=args.r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    train_tok = train_ds.map(
        lambda ex: tokenize_function(ex, tokenizer=tokenizer, max_length=args.max_length),
        batched=True,
        remove_columns=train_ds.column_names,
    )
    eval_tok = eval_ds.map(
        lambda ex: tokenize_function(ex, tokenizer=tokenizer, max_length=args.max_length),
        batched=True,
        remove_columns=eval_ds.column_names,
    )
    test_tok = test_ds.map(
        lambda ex: tokenize_function(ex, tokenizer=tokenizer, max_length=args.max_length),
        batched=True,
        remove_columns=test_ds.column_names,
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=args.bf16,
        fp16=args.fp16,
        report_to=["none"],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    trainer = SafeCausalLMTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        tokenizer=tokenizer,
    )

    logger.info("Start training...")
    train_result = trainer.train()

    logger.info("Evaluating best checkpoint on validation split...")
    final_val_metrics = trainer.evaluate(eval_dataset=eval_tok, metric_key_prefix="val")

    logger.info("Evaluating best checkpoint on test split (loss)...")
    test_loss_metrics = trainer.evaluate(eval_dataset=test_tok, metric_key_prefix="test")

    logger.info("Evaluating best checkpoint on test split (classification metrics)...")
    test_prompts = test_ds["prompt"]
    test_gold = test_ds["target"]
    test_pred: List[str] = []
    for start in range(0, len(test_prompts), args.test_gen_batch_size):
        batch_prompts = test_prompts[start : start + args.test_gen_batch_size]
        test_pred.extend(
            generate_batch_labels(
                model=trainer.model,
                tokenizer=tokenizer,
                prompts=batch_prompts,
                max_new_tokens=args.test_gen_max_new_tokens,
            )
        )
    test_cls_metrics = compute_classification_metrics(test_gold, test_pred)

    logger.info(
        "Test classification: accuracy=%.4f macro_f1=%.4f weighted_f1=%.4f",
        test_cls_metrics["accuracy"],
        test_cls_metrics["macro_f1"],
        test_cls_metrics["weighted_f1"],
    )

    logger.info(
        "Best checkpoint: %s | Best eval_loss: %s",
        trainer.state.best_model_checkpoint,
        trainer.state.best_metric,
    )

    logger.info("Saving LoRA adapter to %s", output_dir)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    meta = {
        "run_name": run_name,
        "data_path": str(args.data_path),
        "model_path": str(args.model_path),
        "output_dir": str(output_dir),
        "labels": LABELS,
        "train_size": len(train_ds),
        "val_size": len(eval_ds),
        "test_size": len(test_ds),
        "train_metrics": train_result.metrics,
        "val_metrics": final_val_metrics,
        "test_loss_metrics": test_loss_metrics,
        "test_classification_metrics": test_cls_metrics,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "args": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
        },
    }
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info("Done. Adapter saved at: %s", output_dir)


if __name__ == "__main__":
    main()
