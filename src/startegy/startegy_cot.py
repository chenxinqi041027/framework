import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


STRATEGY_LABELS: List[str] = [
    "Question",
    "Reflection of Feelings",
    "Affirmation and Reassurance",
    "Restatement or Paraphrasing",
    "Information",
    "Role-play",
    "Providing Suggestions",
    "Self-disclosure",
]

DEFAULT_DATA_PATH = Path("/data2/xqchen/framework/data/clean.json")
DEFAULT_MODEL_PATH = Path("/data2/xqchen/models/Qwen3-14B")
DEFAULT_OUTPUT_DIR = Path("/data2/xqchen/framework/output/strategy")
DEFAULT_LOG_DIR = Path("/data2/xqchen/framework/log/strategy")


@dataclass
class StrategySample:
    dialog_id: str
    turn_id: str
    turn_index: int
    seeker_text: str
    history_text: str
    emotion_label: str
    gold_strategy: str


def timestamp() -> str:
    from datetime import datetime

    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_text(path: Path, content: str) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write(content)


def canonical_strategy_label(label: str) -> str:
    t = (label or "").strip().lower()
    mapping = {
        "question": "Question",
        "questions": "Question",
        "reflection of feelings": "Reflection of Feelings",
        "reflection": "Reflection of Feelings",
        "affirmation and reassurance": "Affirmation and Reassurance",
        "reassurance": "Affirmation and Reassurance",
        "restatement or paraphrasing": "Restatement or Paraphrasing",
        "restatement": "Restatement or Paraphrasing",
        "paraphrasing": "Restatement or Paraphrasing",
        "information": "Information",
        "role-play": "Role-play",
        "role play": "Role-play",
        "providing suggestions": "Providing Suggestions",
        "suggestions": "Providing Suggestions",
        "self-disclosure": "Self-disclosure",
        "self disclosure": "Self-disclosure",
    }
    if t in mapping:
        return mapping[t]
    return "Unknown"


def normalize_prediction(text: str) -> str:
    lowered = (text or "").strip().lower()
    for label in STRATEGY_LABELS:
        if lowered == label.lower():
            return label
    for label in STRATEGY_LABELS:
        if label.lower() in lowered:
            return label
    return canonical_strategy_label(text)


def format_history(dialog: Sequence[Dict[str, Any]], end_index: int, max_turns: int = 8) -> str:
    start = max(0, end_index - max_turns + 1)
    lines: List[str] = []
    for idx, turn in enumerate(dialog[start : end_index + 1], start=start):
        speaker = turn.get("speaker", "Unknown")
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"{idx}. {speaker}: {content}")
    return "\n".join(lines)


def find_next_supporter_strategy(dialog: Sequence[Dict[str, Any]], start_index: int) -> str:
    for turn in dialog[start_index + 1 :]:
        if turn.get("speaker") == "Seeker":
            return "Unknown"
        if turn.get("speaker") != "Supporter":
            continue
        strategy = turn.get("strategy")
        if isinstance(strategy, list) and strategy:
            return canonical_strategy_label(str(strategy[0]))
        if isinstance(strategy, str) and strategy.strip():
            return canonical_strategy_label(strategy)
        return "Unknown"
    return "Unknown"


def load_strategy_samples(data_path: Path) -> List[StrategySample]:
    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    samples: List[StrategySample] = []
    for item in data:
        dialog_id = str(item.get("dialog_id", ""))
        dialog = item.get("dialog", [])
        for idx, turn in enumerate(dialog):
            if turn.get("speaker") != "Seeker":
                continue

            seeker_text = (turn.get("content") or "").strip()
            if not seeker_text:
                continue

            gold_strategy = find_next_supporter_strategy(dialog, idx)
            if gold_strategy == "Unknown":
                continue

            emotion_label = str(
                turn.get("emotion")
                or turn.get("pred_emotion")
                or turn.get("gold_emotion")
                or item.get("emotion")
                or item.get("pred_emotion")
                or item.get("gold_emotion")
                or item.get("emotion_type")
                or "unknown"
            ).strip() or "unknown"

            samples.append(
                StrategySample(
                    dialog_id=dialog_id,
                    turn_id=str(turn.get("id", "")),
                    turn_index=idx,
                    seeker_text=seeker_text,
                    history_text=format_history(dialog, idx),
                    emotion_label=emotion_label,
                    gold_strategy=gold_strategy,
                )
            )
    return samples


def load_model(model_path: Path):
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()
    return tokenizer, model


def generate_batch_responses(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    prompts: Sequence[str],
    max_new_tokens: int,
) -> List[str]:
    if not prompts:
        return []

    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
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

    responses: List[str] = []
    for i, prompt_len in enumerate(prompt_lengths):
        output_ids = outputs[i][prompt_len:]
        responses.append(tokenizer.decode(output_ids, skip_special_tokens=True).strip())
    return responses


def parse_scores_from_output(output: str) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for label in STRATEGY_LABELS:
        # try to find pattern like "Label: 0.75" or "Label - 75"
        pattern = re.compile(re.escape(label) + r"\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
        m = pattern.search(output)
        if m:
            try:
                val = float(m.group(1))
                # if scores look like 0-1, keep; if 0-100, scale to 0-1
                if val > 1.0:
                    val = val / 100.0
                scores[label] = max(0.0, min(1.0, val))
            except Exception:
                continue

    # fallback: if no per-label scores parsed, look for all floats and assign in order
    if not scores:
        nums = re.findall(r"([0-9]+(?:\.[0-9]+)?)", output)
        vals = [float(n) for n in nums]
        if vals:
            # normalize and assign to labels in order
            norm = [v / max(vals) if max(vals) else 0.0 for v in vals]
            for i, label in enumerate(STRATEGY_LABELS):
                if i < len(norm):
                    scores[label] = max(0.0, min(1.0, norm[i]))
                else:
                    scores[label] = 0.0

    # ensure all labels present
    for label in STRATEGY_LABELS:
        if label not in scores:
            scores[label] = 0.0

    return scores


def summarize_metrics(samples: Sequence[StrategySample], predictions: Sequence[str]) -> Dict[str, Any]:
    # copy of the earlier summarize_metrics but minimal
    confusion = {g: {p: 0 for p in STRATEGY_LABELS} for g in STRATEGY_LABELS}
    for sample, pred in zip(samples, predictions):
        gold = sample.gold_strategy
        if gold not in confusion:
            continue
        pred_label = pred if pred in confusion[gold] else "Question"
        confusion[gold][pred_label] += 1

    total = len(samples)
    accuracy = sum(confusion[l][l] for l in STRATEGY_LABELS) / total if total else 0.0

    macro_f1 = 0.0
    weighted_f1 = 0.0
    weighted_precision_sum = 0.0
    weighted_recall_sum = 0.0
    supports = 0
    per_class: Dict[str, Dict[str, float]] = {}

    for label in STRATEGY_LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[g][label] for g in STRATEGY_LABELS if g != label)
        fn = sum(confusion[label][p] for p in STRATEGY_LABELS if p != label)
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
        weighted_precision_sum += precision * support
        weighted_recall_sum += recall * support
        supports += support

    macro_f1 = macro_f1 / len(STRATEGY_LABELS) if STRATEGY_LABELS else 0.0
    weighted_f1 = weighted_f1 / supports if supports else 0.0
    weighted_precision = weighted_precision_sum / supports if supports else 0.0
    weighted_recall = weighted_recall_sum / supports if supports else 0.0

    return {
        "sample_count": total,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "per_class": per_class,
        "gold_distribution": dict(Counter(sample.gold_strategy for sample in samples)),
        "pred_distribution": dict(Counter(predictions)),
    }


def build_prompt_cot(sample) -> str:
    label_text = ", ".join(STRATEGY_LABELS)
    return (
        "You are an expert in psychotherapy dialogue analysis.\n"
        "This dataset contains structured clinical interactions, where each Supporter turn is annotated with a specific therapeutic intervention strategy.\n"
        "Your task is to analyze the Seeker's current utterance and the dialogue context, then reason about the most appropriate Supporter strategy for the next turn.\n\n"
        "Psy-Insight reflects Cognitive Behaviour Therapy and related modalities, where therapists frequently use exploratory and Socratic questioning to guide clients.\n\n"
        "Please follow these steps precisely:\n\n"
        "1) Analysis:\n"
        "   - Briefly infer the most likely emotional causes, cognitive patterns, or maintaining factors behind the Seeker's current distress.\n"
        "   - Focus on emotions (e.g., anxiety, shame, hopelessness) and cognitive themes (e.g., catastrophizing, mind-reading, all-or-nothing thinking).\n\n"
        "2) Strategy reasoning:\n"
        "   - Based on the emotional and cognitive analysis, explain which types of therapeutic strategies would be most appropriate (e.g., exploratory questioning, clarification, guided discovery, reflection, normalization).\n"
        "   - When multiple strategies appear plausible, prefer those that promote cognitive exploration, clarification, or guided discovery.\n"
        "   - In ambiguous or uncertain cases, explicitly justify defaulting to Question-type strategies, as they align with the therapeutic norms in this dataset.\n\n"
        "3) Scoring:\n"
        "   - For each candidate strategy label below, assign a numeric score between 0 and 1 indicating how appropriate it is for the next Supporter turn.\n"
        "   - Use the format `Label: 0.75` on its own line for each label.\n\n"
        "   - Usually, Question strategies will receive higher scores due to the dataset's emphasis on Socratic and exploratory questioning, but assign scores based on your analysis and reasoning.\n\n"
        "4) Selection:\n"
        "   - On a separate line, state the single best strategy using the format: `Selected: <Label>`.\n\n"
        "Candidate labels:\n"
        f"{label_text}\n\n"
        "Dialogue history:\n"
        f"{sample.history_text}\n\n"
        "Current emotion label (auxiliary):\n"
        f"{sample.emotion_label}\n\n"
        "Current Seeker utterance:\n"
        f"{sample.seeker_text}\n\n"

        "IMPORTANT:\n"
        " - You can output your analysis, reasoning, or scores when thinking step by step.\n"
        " - But only output the final selected strategy label.\n"
        "Output now:\n"
    )


def parse_selected_label(output: str, scores: Dict[str, float]) -> str:
    # try to find explicit Selected line
    m = re.search(r"Selected\s*[:\-]?\s*(.+)", output, re.IGNORECASE)
    if m:
        label = canonical_strategy_label(m.group(1).strip())
        if label in STRATEGY_LABELS:
            return label

    # otherwise pick highest after applying question bias
    # boost Question to encourage asking
    scores = dict(scores)
    scores["Question"] = min(1.0, scores.get("Question", 0.0) + 0.10)
    best = max(scores.items(), key=lambda x: x[1])[0]
    return best


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CoT strategy classification for psychotherapy dataset")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.log_dir)

    run_tag = f"strategy_cot_{timestamp()}"
    samples = load_strategy_samples(args.data_path)
    if args.limit is not None:
        samples = samples[: args.limit]

    tokenizer, model = load_model(args.model_path)

    log_path = args.log_dir / f"{run_tag}.jsonl"
    predictions: List[str] = []
    raw_outputs_all: List[str] = []

    with log_path.open("w", encoding="utf-8") as log_file:
        for start in tqdm(range(0, len(samples), args.batch_size), desc="Predicting strategies (CoT)"):
            batch_samples = samples[start : start + args.batch_size]
            prompts = [build_prompt_cot(s) for s in batch_samples]
            raw_outputs = generate_batch_responses(
                tokenizer=tokenizer,
                model=model,
                prompts=prompts,
                max_new_tokens=args.max_new_tokens,
            )

            for sample, raw_output in zip(batch_samples, raw_outputs):
                raw_outputs_all.append(raw_output)
                scores = parse_scores_from_output(raw_output)
                selected = parse_selected_label(raw_output, scores)
                normalized = normalize_prediction(selected)
                predictions.append(normalized)

                log_file.write(
                    json.dumps(
                        {
                            "dialog_id": sample.dialog_id,
                            "turn_id": sample.turn_id,
                            "turn_index": sample.turn_index,
                            "seeker_text": sample.seeker_text,
                            "emotion_label": sample.emotion_label,
                            "gold_strategy": sample.gold_strategy,
                            "predicted_strategy": normalized,
                            "scores": scores,
                            "raw_output": raw_output,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    metrics = summarize_metrics(samples, predictions)
    result_payload = {
        "mode": "strategy_cot",
        "model_path": str(args.model_path),
        "data_path": str(args.data_path),
        "labels": STRATEGY_LABELS,
        "metrics": metrics,
        "log_path": str(log_path),
    }

    result_json_path = args.output_dir / f"{run_tag}_metrics.json"
    result_txt_path = args.output_dir / f"{run_tag}_summary.txt"
    write_json(result_json_path, result_payload)
    # brief summary
    lines = [
        f"sample_count: {metrics['sample_count']}",
        f"accuracy: {metrics['accuracy']:.4f}",
        f"weighted_precision: {metrics.get('weighted_precision', 0.0):.4f}",
        f"weighted_recall: {metrics.get('weighted_recall', 0.0):.4f}",
        f"macro_f1: {metrics['macro_f1']:.4f}",
        f"weighted_f1: {metrics['weighted_f1']:.4f}",
    ]
    write_text(result_txt_path, "\n".join(lines))

    print("\n".join(lines))
    print(f"log_path: {log_path}")
    print(f"result_json: {result_json_path}")
    print(f"result_txt: {result_txt_path}")


if __name__ == "__main__":
    main()
