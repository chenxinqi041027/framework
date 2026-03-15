import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
from tqdm import tqdm


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
JUDGE_SRC = WORKSPACE_ROOT / "Judge" / "src"
if str(JUDGE_SRC) not in sys.path:
    sys.path.insert(0, str(JUDGE_SRC))

from comet_client import build_comet_client_or_none  # type: ignore
from nokb_framework.comet_features import generate_commonsense  # type: ignore
from nokb_framework.heal_retriever import HealRetriever  # type: ignore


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

CATEGORY_TO_LABEL = {
    "questions": "Question",
    "reflection of feelings": "Reflection of Feelings",
    "affirmation and reassurance": "Affirmation and Reassurance",
    "restatement or paraphrasing": "Restatement or Paraphrasing",
    "information": "Information",
    "role-play": "Role-play",
    "providing suggestions": "Providing Suggestions",
    "self-disclosure": "Self-disclosure",
}

DEFAULT_DATA_PATH = Path("/data2/xqchen/framework/data/clean.json")
DEFAULT_MODEL_PATH = Path("/data2/xqchen/models/Qwen3-14B")
DEFAULT_OUTPUT_DIR = Path("/data2/xqchen/framework/output/strategy")
DEFAULT_LOG_DIR = Path("/data2/xqchen/framework/log/strategy")
DEFAULT_HEAL_DIR = Path("/data2/xqchen/Judge/model/HEAL")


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
        "affirmation": "Affirmation and Reassurance",
        "reassurance": "Affirmation and Reassurance",
        "restatement or paraphrasing": "Restatement or Paraphrasing",
        "restatement": "Restatement or Paraphrasing",
        "paraphrasing": "Restatement or Paraphrasing",
        "information": "Information",
        "role-play": "Role-play",
        "role play": "Role-play",
        "roleplay": "Role-play",
        "providing suggestions": "Providing Suggestions",
        "suggestion": "Providing Suggestions",
        "suggestions": "Providing Suggestions",
        "self-disclosure": "Self-disclosure",
        "self disclosure": "Self-disclosure",
        "selfdisclosure": "Self-disclosure",
    }
    return mapping.get(t, "Unknown")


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
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    tokenizer: Any,
    model: Any,
    prompts: Sequence[str],
    max_new_tokens: int,
    enable_thinking: bool,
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
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    responses: List[str] = []
    for i, prompt_len in enumerate(prompt_lengths):
        output_ids = outputs[i][prompt_len:]
        responses.append(tokenizer.decode(output_ids, skip_special_tokens=True).strip())
    return responses


def compute_comet_priors(commonsense_facts: List[Dict[str, Any]]) -> Dict[str, float]:
    relation_to_category = {
        "xNeed": "Providing Suggestions",
        "xIntent": "Providing Suggestions",
        "xWant": "Providing Suggestions",
        "oWant": "Question",
        "xReact": "Affirmation and Reassurance",
        "oReact": "Reflection of Feelings",
        "xEffect": "Information",
        "oEffect": "Information",
    }
    priors = {label: 0.0 for label in STRATEGY_LABELS}
    total = max(len(commonsense_facts), 1)
    for fact in commonsense_facts:
        category = relation_to_category.get(str(fact.get("relation", "")))
        if category:
            priors[category] += 1.0 / total
    return priors


def compute_heal_priors(heal_result: Dict[str, Any]) -> Dict[str, float]:
    priors = {label: 0.0 for label in STRATEGY_LABELS}
    for k, v in (heal_result.get("strategy_priors") or {}).items():
        mapped = CATEGORY_TO_LABEL.get(str(k).strip().lower())
        if mapped:
            priors[mapped] = float(v)
    return priors


def build_expanded_query(sample: StrategySample, commonsense_facts: List[Dict[str, Any]]) -> str:
    parts = [f"utterance: {sample.seeker_text}", f"emotion: {sample.emotion_label}"]
    for fact in commonsense_facts[:8]:
        rel = fact.get("relation", "")
        tail = fact.get("tail", "")
        if tail:
            parts.append(f"{rel}: {tail}")
    return " [SEP] ".join(parts)


def build_evidence_text(commonsense_facts: List[Dict[str, Any]], heal_result: Dict[str, Any]) -> str:
    comet_lines = [
        f"- {fact.get('relation', '')}: {fact.get('tail', '')}"
        for fact in commonsense_facts[:8]
        if fact.get("tail")
    ]
    stressor_lines = [
        f"- {item.get('label', '')} (score={item.get('score', 0.0)})"
        for item in (heal_result.get("top_stressors") or [])[:3]
    ]
    expectation_lines = [
        f"- {item.get('label', '')} (score={item.get('score', 0.0)})"
        for item in (heal_result.get("top_expectations") or [])[:3]
    ]
    response_lines = [
        f"- [{item.get('strategy', 'other')}] {item.get('text', '')} (score={item.get('score', 0.0)})"
        for item in (heal_result.get("top_responses") or [])[:5]
    ]

    return (
        "COMET facts:\n"
        + ("\n".join(comet_lines) if comet_lines else "- None")
        + "\n\nHEAL top stressors:\n"
        + ("\n".join(stressor_lines) if stressor_lines else "- None")
        + "\n\nHEAL top expectations:\n"
        + ("\n".join(expectation_lines) if expectation_lines else "- None")
        + "\n\nHEAL top responses:\n"
        + ("\n".join(response_lines) if response_lines else "- None")
    )


def build_prompt_no_cot(sample: StrategySample, evidence_text: str) -> str:
    labels = ", ".join(STRATEGY_LABELS)
    return (
        "You are an expert in psychotherapy dialogue analysis.\n"
        "This dataset contains structured clinical interactions, where each Supporter turn is annotated with a therapeutic intervention strategy.\n"
        "Your task is to determine the most appropriate Supporter strategy for the next turn, based on the Seeker's current utterance and the dialogue context.\n\n"
        "Choose only one label from this list:\n"
        f"{labels}\n\n"
        "Guidelines:\n"
        " - Psy-Insight reflects Cognitive Behaviour Therapy and related modalities, where therapists frequently use exploratory and Socratic questioning to guide clients.\n"
        " - When multiple strategies appear plausible, prefer strategies that promote cognitive exploration, clarification, or guided discovery.\n"
        " - In ambiguous or uncertain cases, default to Question-type strategies, as they align with the therapeutic norms in this dataset.\n"
        " - Output only the label name, nothing else.\n\n"
        "Dialogue history:\n"
        f"{sample.history_text}\n\n"
        "Current emotion label (auxiliary):\n"
        f"{sample.emotion_label}\n\n"
        "Current Seeker utterance:\n"
        f"{sample.seeker_text}\n\n"
        f"{evidence_text}\n\n"
        "Supporter strategy label:\n"
    )


def build_prompt_cot(sample: StrategySample, evidence_text: str) -> str:
    labels = ", ".join(STRATEGY_LABELS)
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
        f"{labels}\n\n"
        "Dialogue history:\n"
        f"{sample.history_text}\n\n"
        "Current emotion label (auxiliary):\n"
        f"{sample.emotion_label}\n\n"
        "Current Seeker utterance:\n"
        f"{sample.seeker_text}\n\n"
        f"{evidence_text}\n\n"
        "IMPORTANT:\n"
        " - You can output your analysis, reasoning, or scores when thinking step by step.\n"
        " - But only output the final selected strategy label.\n"
        "Output now:\n"
    )


def parse_selected_label(raw_output: str) -> str:
    m = re.search(r"final\s+strategy\s*[:：]\s*(.+)", raw_output, flags=re.IGNORECASE)
    if m:
        label = normalize_prediction(m.group(1).strip())
        if label in STRATEGY_LABELS:
            return label
    return normalize_prediction(raw_output)


def parse_cot_scores(raw_output: str) -> Dict[str, float]:
    scores = {label: 0.0 for label in STRATEGY_LABELS}
    for label in STRATEGY_LABELS:
        pattern = re.compile(re.escape(label) + r"\s*[:\-]\s*([0-9]+(?:\.[0-9]+)?)", flags=re.IGNORECASE)
        m = pattern.search(raw_output)
        if not m:
            continue
        val = float(m.group(1))
        if val > 1.0:
            val = val / 100.0
        scores[label] = max(0.0, min(1.0, val))
    return scores


def blend_scores(
    llm_scores: Dict[str, float],
    heal_priors: Dict[str, float],
    comet_priors: Dict[str, float],
    question_bias: float,
) -> Dict[str, float]:
    blended: Dict[str, float] = {}
    for label in STRATEGY_LABELS:
        blended[label] = (
            float(llm_scores.get(label, 0.0))
            + 0.35 * float(heal_priors.get(label, 0.0))
            + 0.15 * float(comet_priors.get(label, 0.0))
            + (question_bias if label == "Question" else 0.0)
        )
    return blended


def summarize_metrics(samples: Sequence[StrategySample], predictions: Sequence[str]) -> Dict[str, Any]:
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


def build_summary_text(metrics: Dict[str, Any]) -> str:
    lines = [
        f"sample_count: {metrics['sample_count']}",
        f"accuracy: {metrics['accuracy']:.4f}",
        f"weighted_precision: {metrics.get('weighted_precision', 0.0):.4f}",
        f"weighted_recall: {metrics.get('weighted_recall', 0.0):.4f}",
        f"macro_f1: {metrics['macro_f1']:.4f}",
        f"weighted_f1: {metrics['weighted_f1']:.4f}",
        "",
        "per_class:",
    ]
    for label in STRATEGY_LABELS:
        row = metrics["per_class"].get(label, {})
        lines.append(
            f"{label}: precision={row.get('precision', 0.0):.4f}, recall={row.get('recall', 0.0):.4f}, f1={row.get('f1', 0.0):.4f}, support={int(row.get('support', 0))}"
        )
    return "\n".join(lines)


def run_strategy_pipeline(
    use_cot: bool,
    data_path: Path,
    model_path: Path,
    output_dir: Path,
    log_dir: Path,
    heal_dir: Path,
    limit: int | None,
    batch_size: int,
    max_new_tokens: int,
    question_bias: float,
    enable_thinking: bool,
) -> Tuple[Path, Path, Path, Dict[str, Any]]:
    ensure_dir(output_dir)
    ensure_dir(log_dir)

    mode_name = "strategy_comet_heal_cot" if use_cot else "strategy_comet_heal_no_cot"
    effective_enable_thinking = True if use_cot else enable_thinking
    run_tag = f"{mode_name}_{timestamp()}"

    samples = load_strategy_samples(data_path)
    if limit is not None:
        samples = samples[:limit]

    tokenizer, model = load_model(model_path)
    comet = build_comet_client_or_none()
    heal = HealRetriever(heal_dir)

    log_path = log_dir / f"{run_tag}.jsonl"
    predictions: List[str] = []

    with log_path.open("w", encoding="utf-8") as log_file:
        for start in tqdm(range(0, len(samples), batch_size), desc=f"Predicting ({mode_name})"):
            batch_samples = samples[start : start + batch_size]
            batch_prompts: List[str] = []
            batch_meta: List[Dict[str, Any]] = []

            for sample in batch_samples:
                commonsense_facts = generate_commonsense(sample.seeker_text, comet, relations=None, num_return_sequences=1)
                expanded_query = build_expanded_query(sample, commonsense_facts)
                heal_result = heal.retrieve(expanded_query, emotion=sample.emotion_label) if heal.is_available() else {
                    "top_stressors": [],
                    "top_expectations": [],
                    "top_responses": [],
                    "strategy_priors": {},
                }
                evidence_text = build_evidence_text(commonsense_facts, heal_result)
                prompt = build_prompt_cot(sample, evidence_text) if use_cot else build_prompt_no_cot(sample, evidence_text)
                batch_prompts.append(prompt)
                batch_meta.append(
                    {
                        "sample": sample,
                        "commonsense_facts": commonsense_facts,
                        "heal_result": heal_result,
                        "expanded_query": expanded_query,
                    }
                )

            raw_outputs = generate_batch_responses(
                tokenizer=tokenizer,
                model=model,
                prompts=batch_prompts,
                max_new_tokens=max_new_tokens,
                enable_thinking=effective_enable_thinking,
            )

            for prompt, raw_output, meta in zip(batch_prompts, raw_outputs, batch_meta):
                sample: StrategySample = meta["sample"]
                heal_priors = compute_heal_priors(meta["heal_result"])
                comet_priors = compute_comet_priors(meta["commonsense_facts"])

                if use_cot:
                    llm_scores = parse_cot_scores(raw_output)
                    selected_from_text = parse_selected_label(raw_output)
                    if selected_from_text in STRATEGY_LABELS and llm_scores.get(selected_from_text, 0.0) == 0.0:
                        llm_scores[selected_from_text] = 1.0
                else:
                    selected_from_text = parse_selected_label(raw_output)
                    llm_scores = {label: 0.0 for label in STRATEGY_LABELS}
                    if selected_from_text in STRATEGY_LABELS:
                        llm_scores[selected_from_text] = 1.0

                blended_scores = blend_scores(
                    llm_scores=llm_scores,
                    heal_priors=heal_priors,
                    comet_priors=comet_priors,
                    question_bias=question_bias,
                )
                predicted = max(blended_scores.items(), key=lambda x: x[1])[0]
                predictions.append(predicted)

                log_file.write(
                    json.dumps(
                        {
                            "dialog_id": sample.dialog_id,
                            "turn_id": sample.turn_id,
                            "turn_index": sample.turn_index,
                            "seeker_text": sample.seeker_text,
                            "emotion_label": sample.emotion_label,
                            "gold_strategy": sample.gold_strategy,
                            "predicted_strategy": predicted,
                            "llm_selected": selected_from_text,
                            "llm_scores": llm_scores,
                            "heal_priors": heal_priors,
                            "comet_priors": comet_priors,
                            "blended_scores": blended_scores,
                            "expanded_query": meta["expanded_query"],
                            "commonsense_facts": meta["commonsense_facts"],
                            "heal_retrieval": {
                                "top_stressors": meta["heal_result"].get("top_stressors", []),
                                "top_expectations": meta["heal_result"].get("top_expectations", []),
                                "top_responses": meta["heal_result"].get("top_responses", []),
                                "strategy_priors": meta["heal_result"].get("strategy_priors", {}),
                            },
                            "prompt": prompt,
                            "raw_output": raw_output,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    metrics = summarize_metrics(samples, predictions)
    result_payload = {
        "mode": mode_name,
        "model_path": str(model_path),
        "data_path": str(data_path),
        "heal_dir": str(heal_dir),
        "labels": STRATEGY_LABELS,
        "question_bias": question_bias,
        "metrics": metrics,
        "log_path": str(log_path),
    }

    result_json_path = output_dir / f"{run_tag}_metrics.json"
    result_txt_path = output_dir / f"{run_tag}_summary.txt"
    write_json(result_json_path, result_payload)
    write_text(result_txt_path, build_summary_text(metrics))

    return result_json_path, result_txt_path, log_path, metrics
