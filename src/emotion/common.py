import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
from sklearn.metrics import accuracy_score, classification_report
from transformers import AutoModelForCausalLM, AutoTokenizer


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

LABEL_LOOKUP = {label.lower(): label for label in LABELS}

DEFAULT_DATA_PATH = Path("/data2/xqchen/framework/data/en_data_version7.json")
DEFAULT_MODEL_PATH = Path("/data2/xqchen/models/Qwen3-8B")
DEFAULT_OUTPUT_DIR = Path("/data2/xqchen/framework/output")
DEFAULT_LOG_DIR = Path("/data2/xqchen/framework/log")


@dataclass
class Sample:
    dialog_id: str
    turn_id: str
    turn_index: int
    content: str
    gold_labels: List[str]
    primary_gold: str
    topic: str
    psychotherapy: str
    background: str
    history_text: str


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_label(text: str) -> str:
    lowered = text.strip().lower()
    if lowered in LABEL_LOOKUP:
        return LABEL_LOOKUP[lowered]

    pattern = r"\b(" + "|".join(re.escape(label.lower()) for label in LABELS) + r")\b"
    match = re.search(pattern, lowered)
    if match:
        return LABEL_LOOKUP[match.group(1)]
    return "Unknown"


def load_model(model_path: Path) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()
    return tokenizer, model


def format_history(dialog: Sequence[Dict[str, Any]], end_index: int) -> str:
    lines: List[str] = []
    for idx, turn in enumerate(dialog[: end_index + 1]):
        speaker = turn.get("speaker", "Unknown")
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        lines.append(f"{idx}. {speaker}: {content}")
    return "\n".join(lines)


def load_seeker_samples(data_path: Path) -> List[Sample]:
    with data_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    samples: List[Sample] = []
    for item in data:
        dialog = item.get("dialog", [])
        for index, turn in enumerate(dialog):
            if turn.get("speaker") != "Seeker":
                continue

            raw_labels = turn.get("emotional label", []) or []
            gold_labels = [label for label in raw_labels if label in LABELS]
            if not gold_labels:
                continue

            samples.append(
                Sample(
                    dialog_id=item.get("dialog_id", ""),
                    turn_id=turn.get("id", ""),
                    turn_index=index,
                    content=(turn.get("content") or "").strip(),
                    gold_labels=gold_labels,
                    primary_gold=gold_labels[0],
                    topic=item.get("topic", ""),
                    psychotherapy=item.get("psychotherapy", ""),
                    background=item.get("background", ""),
                    history_text=format_history(dialog, index),
                )
            )
    return samples


def generate_response(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    prompt: str,
    enable_thinking: bool,
    max_new_tokens: int,
) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    output_ids = outputs[0][inputs.input_ids.shape[1] :]
    return tokenizer.decode(output_ids, skip_special_tokens=True).strip()


def generate_batch_responses(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    prompts: Sequence[str],
    enable_thinking: bool,
    max_new_tokens: int,
) -> List[str]:
    if not prompts:
        return []

    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        for prompt in prompts
    ]
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    prompt_lengths = inputs.attention_mask.sum(dim=1).tolist()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    responses: List[str] = []
    for row_index, prompt_length in enumerate(prompt_lengths):
        output_ids = outputs[row_index][prompt_length:]
        responses.append(tokenizer.decode(output_ids, skip_special_tokens=True).strip())
    return responses


def summarize_metrics(samples: Sequence[Sample], predictions: Sequence[str]) -> Dict[str, Any]:
    y_pred = list(predictions)
    strict_y_true = [sample.primary_gold for sample in samples]
    matched_y_true = [
        prediction if prediction in sample.gold_labels else sample.primary_gold
        for sample, prediction in zip(samples, y_pred)
    ]

    report = classification_report(
        matched_y_true,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    any_match = sum(
        1 for sample, prediction in zip(samples, y_pred) if prediction in sample.gold_labels
    )
    multi_label_count = sum(1 for sample in samples if len(sample.gold_labels) > 1)

    metrics = {
        "sample_count": len(samples),
        "multi_label_sample_count": multi_label_count,
        "strict_primary_label_accuracy": accuracy_score(strict_y_true, y_pred),
        "accepted_label_accuracy": accuracy_score(matched_y_true, y_pred),
        "match_any_gold_accuracy": any_match / len(samples) if samples else 0.0,
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_precision": report["weighted avg"]["precision"],
        "weighted_recall": report["weighted avg"]["recall"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "classification_report": report,
    }
    return metrics


def build_summary_text(metrics: Dict[str, Any]) -> str:
    lines = [
        f"sample_count: {metrics['sample_count']}",
        f"multi_label_sample_count: {metrics['multi_label_sample_count']}",
        f"strict_primary_label_accuracy: {metrics['strict_primary_label_accuracy']:.4f}",
        f"accepted_label_accuracy: {metrics['accepted_label_accuracy']:.4f}",
        f"match_any_gold_accuracy: {metrics['match_any_gold_accuracy']:.4f}",
        f"macro_precision: {metrics['macro_precision']:.4f}",
        f"macro_recall: {metrics['macro_recall']:.4f}",
        f"macro_f1: {metrics['macro_f1']:.4f}",
        f"weighted_precision: {metrics['weighted_precision']:.4f}",
        f"weighted_recall: {metrics['weighted_recall']:.4f}",
        f"weighted_f1: {metrics['weighted_f1']:.4f}",
        "",
        "per_label:",
    ]

    report = metrics["classification_report"]
    for label in LABELS:
        label_report = report.get(label, {})
        lines.append(
            (
                f"{label}: precision={label_report.get('precision', 0.0):.4f}, "
                f"recall={label_report.get('recall', 0.0):.4f}, "
                f"f1={label_report.get('f1-score', 0.0):.4f}, "
                f"support={int(label_report.get('support', 0))}"
            )
        )
    return "\n".join(lines)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def write_text(path: Path, content: str) -> None:
    with path.open("w", encoding="utf-8") as file:
        file.write(content)
