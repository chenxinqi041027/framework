import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer


DEFAULT_DATA_PATH = Path("/data2/xqchen/framework/data/clean.json")
DEFAULT_QWEN_PATH = Path("/data2/xqchen/models/Qwen3-8B")
DEFAULT_COMET_PATH = Path("/data2/xqchen/Judge/model/comet-atomic_2020_BART")
DEFAULT_HEAL_ROOT = Path("/data2/xqchen/Judge/model/HEAL")
DEFAULT_OUTPUT_DIR = Path("/data2/xqchen/framework/output/strategy")
DEFAULT_LOG_DIR = Path("/data2/xqchen/framework/log/strategy")

COMET_RELATIONS = [
    "xIntent",
    "xReact",
    "oReact",
    "xEffect",
    "oEffect",
    "xNeed",
    "xWant",
    "oWant",
]

STRATEGY_LABELS = [
    "Affirmation and Reassurance",
    "Information",
    "Providing Suggestions",
    "Question",
    "Reflection of Feelings",
    "Restatement or Paraphrasing",
    "Role-play",
    "Self-disclosure",
]


@dataclass
class StrategySample:
    dialog_id: str
    turn_id: str
    turn_index: int
    seeker_text: str
    emotion_label: str
    history_text: str
    gold_strategy: str


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def canonical_strategy_label(label: str) -> str:
    t = (label or "").strip().lower()
    mapping = {
        "reassurance": "Affirmation and Reassurance",
        "affirmation and reassurance": "Affirmation and Reassurance",
        "affirmation": "Affirmation and Reassurance",
        "information": "Information",
        "providingsuggestions": "Providing Suggestions",
        "providing suggestions": "Providing Suggestions",
        "providing suggestion": "Providing Suggestions",
        "suggestion": "Providing Suggestions",
        "suggestions": "Providing Suggestions",
        "question": "Question",
        "questions": "Question",
        "reflectionoffeelings": "Reflection of Feelings",
        "reflectionoffeeling": "Reflection of Feelings",
        "reflection of feeling": "Reflection of Feelings",
        "reflection of feelings": "Reflection of Feelings",
        "reflection": "Reflection of Feelings",
        "restatement": "Restatement or Paraphrasing",
        "restatement or paraphrasing": "Restatement or Paraphrasing",
        "paraphrasing": "Restatement or Paraphrasing",
        "role-play": "Role-play",
        "roleplay": "Role-play",
        "role play": "Role-play",
        "self-disclosure": "Self-disclosure",
        "selfdisclosure": "Self-disclosure",
        "self disclosure": "Self-disclosure",
    }
    if t in mapping:
        return mapping[t]
    if "question" in t:
        return "Question"
    if "suggest" in t:
        return "Providing Suggestions"
    if "reflect" in t or "feeling" in t:
        return "Reflection of Feelings"
    if "reassur" in t or "affirm" in t:
        return "Affirmation and Reassurance"
    if "inform" in t:
        return "Information"
    if "restat" in t or "paraphr" in t:
        return "Restatement or Paraphrasing"
    if "self" in t and "disclos" in t:
        return "Self-disclosure"
    if "role" in t and "play" in t:
        return "Role-play"
    return "Unknown"


def canonical_emotion_label(raw_label: str) -> str:
    t = (raw_label or "").strip()
    if not t:
        return "Unknown"
    return t


def format_history(dialog: Sequence[Dict[str, Any]], end_index: int, max_turns: int = 8) -> str:
    start = max(0, end_index - max_turns + 1)
    lines: List[str] = []
    for idx, turn in enumerate(dialog[start : end_index + 1], start=start):
        speaker = turn.get("speaker", "Unknown")
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"{idx}. {speaker}: {content}")
    return "\n".join(lines)


def find_next_supporter_strategy(dialog: Sequence[Dict[str, Any]], start_index: int) -> Optional[str]:
    for turn in dialog[start_index + 1 :]:
        if turn.get("speaker") == "Seeker":
            # A newer seeker turn appears before a supporter reply; skip alignment.
            return None
        if turn.get("speaker") != "Supporter":
            continue
        strategy = turn.get("strategy")
        if isinstance(strategy, list) and strategy:
            mapped = canonical_strategy_label(str(strategy[0]))
            return mapped if mapped != "Unknown" else None
        if isinstance(strategy, str) and strategy.strip():
            mapped = canonical_strategy_label(strategy)
            return mapped if mapped != "Unknown" else None
        return None
    return None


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

            raw_emo = turn.get("emotional label", []) or []
            if isinstance(raw_emo, list) and raw_emo:
                emotion = canonical_emotion_label(str(raw_emo[0]))
            elif isinstance(raw_emo, str):
                emotion = canonical_emotion_label(raw_emo)
            else:
                emotion = "Unknown"

            gold_strategy = find_next_supporter_strategy(dialog, idx)
            if not gold_strategy:
                continue
            samples.append(
                StrategySample(
                    dialog_id=dialog_id,
                    turn_id=str(turn.get("id", "")),
                    turn_index=idx,
                    seeker_text=seeker_text,
                    emotion_label=emotion,
                    history_text=format_history(dialog, idx),
                    gold_strategy=gold_strategy,
                )
            )
    return samples


class CometGenerator:
    def __init__(self, model_path: Path, max_new_tokens: int = 24, num_return_sequences: int = 1):
        self.max_new_tokens = max_new_tokens
        self.num_return_sequences = num_return_sequences
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.enabled = model_path.exists()

        self.tokenizer = None
        self.model = None
        if self.enabled:
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            self.model = AutoModelForSeq2SeqLM.from_pretrained(str(model_path)).to(self.device)

    def is_available(self) -> bool:
        return self.enabled and self.model is not None and self.tokenizer is not None

    def generate(self, head: str, relations: List[str]) -> List[Dict[str, str]]:
        if not self.is_available() or not head.strip():
            return []

        queries = [f"{head} {rel} [GEN]" for rel in relations]
        inputs = self.tokenizer(queries, return_tensors="pt", padding=True, truncation=True).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                num_beams=max(4, self.num_return_sequences),
                num_return_sequences=self.num_return_sequences,
                max_new_tokens=self.max_new_tokens,
                early_stopping=True,
            )

        decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        facts: List[Dict[str, str]] = []
        for i, rel in enumerate(relations):
            start = i * self.num_return_sequences
            end = start + self.num_return_sequences
            for tail in decoded[start:end]:
                tail = tail.strip()
                if tail:
                    facts.append({"relation": rel, "tail": tail})
        return facts


class HealRetriever:
    def __init__(self, heal_root: Path):
        self.heal_root = heal_root
        self.graph_root = heal_root / "HEAL"
        self.stressors = self._load_nodes(self.graph_root / "nodes" / "stressors.txt")
        self.expectations = self._load_nodes(self.graph_root / "nodes" / "expectations.txt")
        self.responses = self._load_nodes(self.graph_root / "nodes" / "responses.txt")
        self.stressor_to_response = self._load_edges(self.graph_root / "edges" / "stressors-responses.txt")
        self.expectation_to_response = self._load_edges(self.graph_root / "edges" / "expectations-responses.txt")
        self.response_by_id = {n["id"]: n for n in self.responses}

    def is_available(self) -> bool:
        return bool(self.stressors and self.responses)

    def _load_nodes(self, path: Path) -> List[Dict[str, Any]]:
        if not path.exists():
            return []
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj.get("nodes", [])

    def _load_edges(self, path: Path) -> Dict[str, List[Dict[str, Any]]]:
        if not path.exists():
            return {}
        obj = json.loads(path.read_text(encoding="utf-8"))
        out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for edge in obj.get("edges", []):
            src = str(edge.get("from"))
            out[src].append({"id": str(edge.get("to")), "value": float(edge.get("value", 0.0))})
        return dict(out)

    def _tokenize(self, text: str) -> set:
        return set(re.findall(r"\w+", (text or "").lower()))

    def _safe_text(self, node: Dict[str, Any]) -> str:
        pieces = [str(node.get("label", ""))]
        if node.get("story"):
            pieces.append(str(node["story"]))
        labels = node.get("labels") or []
        if isinstance(labels, list):
            pieces.extend(str(x) for x in labels[:8])
        return " ".join(x for x in pieces if x)

    def _score(self, query_tokens: set, node_text: str, freq: float) -> float:
        target_tokens = self._tokenize(node_text)
        if not query_tokens or not target_tokens:
            return 0.0
        inter = len(query_tokens & target_tokens)
        union = len(query_tokens | target_tokens)
        jaccard = inter / union if union else 0.0
        tf_bonus = min(inter / max(1.0, len(query_tokens)), 1.0)
        freq_bonus = min(torch.log1p(torch.tensor(max(freq, 0.0))).item() / 10.0, 0.5)
        return 0.6 * jaccard + 0.3 * tf_bonus + 0.1 * freq_bonus

    def _response_text(self, response_node: Dict[str, Any]) -> str:
        labels = response_node.get("labels") or []
        if isinstance(labels, list) and labels:
            return str(labels[0])
        return str(response_node.get("label", ""))

    def retrieve(self, query: str, top_k_stressors: int = 3, top_k_expectations: int = 3, top_k_responses: int = 5) -> Dict[str, Any]:
        q = self._tokenize(query)

        stressor_rows = []
        for node in self.stressors:
            s = self._score(q, self._safe_text(node), float(node.get("value", 0.0)))
            if s > 0:
                stressor_rows.append({"id": str(node.get("id")), "label": str(node.get("label", "")), "score": round(s, 4)})
        stressor_rows.sort(key=lambda x: x["score"], reverse=True)
        top_stressors = stressor_rows[:top_k_stressors]

        expectation_rows = []
        for node in self.expectations:
            s = self._score(q, self._safe_text(node), float(node.get("value", 0.0)))
            if s > 0:
                expectation_rows.append({"id": str(node.get("id")), "label": str(node.get("label", "")), "score": round(s, 4)})
        expectation_rows.sort(key=lambda x: x["score"], reverse=True)
        top_expectations = expectation_rows[:top_k_expectations]

        response_scores: Dict[str, Dict[str, Any]] = {}
        for st in top_stressors:
            for edge in self.stressor_to_response.get(st["id"], []):
                rid = edge["id"]
                node = self.response_by_id.get(rid)
                if not node:
                    continue
                base = st["score"] * (1.0 + min(edge.get("value", 0.0), 50.0) / 50.0)
                response_scores.setdefault(rid, {"id": rid, "text": self._response_text(node), "score": 0.0})
                response_scores[rid]["score"] += base

        for ex in top_expectations:
            for edge in self.expectation_to_response.get(ex["id"], []):
                rid = edge["id"]
                node = self.response_by_id.get(rid)
                if not node:
                    continue
                base = ex["score"] * (1.0 + min(edge.get("value", 0.0), 20.0) / 20.0)
                response_scores.setdefault(rid, {"id": rid, "text": self._response_text(node), "score": 0.0})
                response_scores[rid]["score"] += base

        responses = list(response_scores.values())
        for item in responses:
            item["score"] = round(float(item["score"]), 4)
        responses.sort(key=lambda x: x["score"], reverse=True)
        top_responses = responses[:top_k_responses]

        return {
            "top_stressors": top_stressors,
            "top_expectations": top_expectations,
            "top_responses": top_responses,
        }


class QwenReasonStrategyModel:
    def __init__(self, model_path: Path, enable_thinking: bool, max_new_tokens: int):
        self.enable_thinking = enable_thinking
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForCausalLM.from_pretrained(str(model_path), torch_dtype="auto", device_map="auto")
        self.model.eval()

    def generate(self, prompt: str, enable_thinking_override: Optional[bool] = None) -> str:
        use_thinking = self.enable_thinking if enable_thinking_override is None else enable_thinking_override
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=use_thinking,
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        output_ids = outputs[0][inputs.input_ids.shape[1] :]
        return self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()


def build_comet_head(sample: StrategySample) -> str:
    return f"PersonX feels {sample.emotion_label} because {sample.seeker_text}".strip()


def build_prompt(
    sample: StrategySample,
    comet_facts: List[Dict[str, str]],
    heal_result: Dict[str, Any],
) -> str:
    comet_raw = json.dumps(comet_facts, ensure_ascii=False)
    heal_raw = json.dumps(heal_result, ensure_ascii=False)

    return (
        "You are an expert psychotherapy assistant.\n"
        "Given seeker dialogue and emotion label, complete two steps:\n"
        "Step 1: analyze why the seeker has this emotion (reason analysis).\n"
        "Step 2: based on emotion + COMET + HEAL evidence, score every strategy and pick the highest-scoring one.\n"
        "The emotion label is provided by dataset annotation; treat it as fixed input and do not re-predict emotion.\n"
        "Use COMET and HEAL evidence as auxiliary references only.\n\n"
        "Allowed strategies (choose exactly one):\n"
        "Affirmation and Reassurance, Information, Providing Suggestions, Question, Reflection of Feelings, Restatement or Paraphrasing, Role-play, Self-disclosure\n\n"
        "Output format (must follow exactly):\n"
        "Step1_Reason: <one concise sentence>\n"
        "Step2_Scores:\n"
        "Affirmation and Reassurance: <0-10>\n"
        "Information: <0-10>\n"
        "Providing Suggestions: <0-10>\n"
        "Question: <0-10>\n"
        "Reflection of Feelings: <0-10>\n"
        "Restatement or Paraphrasing: <0-10>\n"
        "Role-play: <0-10>\n"
        "Self-disclosure: <0-10>\n"
        "FinalStrategy: <one strategy from the allowed list>\n"
        "FinalReason: <short why this strategy got highest score>\n\n"
        "Attention that final strategy should be determined by the scores, not just copied from the reason analysis.\n\n"
        f"Dialogue history:\n{sample.history_text}\n\n"
        f"Current seeker utterance:\n{sample.seeker_text}\n\n"
        f"Emotion label:\n{sample.emotion_label}\n\n"
        "COMET indexed content (raw JSON, pass-through):\n"
        + (comet_raw if comet_facts else "[]")
        + "\n\nHEAL indexed content (raw JSON, pass-through):\n"
        + (heal_raw if heal_result else "{}")
        + "\n\nAnswer:\n"
    )


def extract_thinking(raw: str) -> str:
    m = re.search(r"<think>(.*?)</think>", raw, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    return ""


def parse_model_output(raw: str) -> Dict[str, Any]:
    reason = ""
    strategy = "Unknown"
    final_reason = ""
    strategy_scores: Dict[str, float] = {}

    score_aliases: Dict[str, List[str]] = {
        "Affirmation and Reassurance": ["Affirmation and Reassurance", "Reassurance", "Affirmation"],
        "Information": ["Information"],
        "Providing Suggestions": ["Providing Suggestions", "ProvidingSuggestions", "Suggestion", "Suggestions"],
        "Question": ["Question", "Questions"],
        "Reflection of Feelings": ["Reflection of Feelings", "ReflectionofFeelings", "Reflection"],
        "Restatement or Paraphrasing": ["Restatement or Paraphrasing", "Restatement", "Paraphrasing"],
        "Role-play": ["Role-play", "Role play", "Roleplay"],
        "Self-disclosure": ["Self-disclosure", "Self disclosure", "Selfdisclosure"],
    }
    score_patterns = {
        label: re.compile(
            rf"^\s*(?:[-*]|\d+[\.)])?\s*(?:{'|'.join(re.escape(x) for x in aliases)})\s*:\s*([0-9]+(?:\.[0-9]+)?)",
            re.IGNORECASE,
        )
        for label, aliases in score_aliases.items()
    }

    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.lower().startswith("<think>") or s.lower().startswith("</think>"):
            continue
        if s.lower().startswith("step1_reason:") or s.lower().startswith("reason:"):
            reason = s.split(":", 1)[1].strip()
        if s.lower().startswith("finalreason:") or s.lower().startswith("final reason:"):
            final_reason = s.split(":", 1)[1].strip()

        normalized = s.lower().replace(" ", "")
        if normalized.startswith("finalstrategy:") or s.lower().startswith("final strategy:") or s.lower().startswith("strategy:"):
            strategy = s.split(":", 1)[1].strip()

        for label, pattern in score_patterns.items():
            m = pattern.match(s)
            if not m:
                continue
            score = float(m.group(1))
            # Keep scores in [0, 10] for stability.
            strategy_scores[label] = max(0.0, min(10.0, score))

    if not reason:
        lines = [
            line.strip()
            for line in raw.splitlines()
            if line.strip() and (not line.strip().lower().startswith("<think>")) and (not line.strip().lower().startswith("</think>"))
        ]
        if lines:
            reason = lines[0]

    # Fallback: scan free-form text for any known strategy mention.
    if (not strategy) or canonical_strategy_label(strategy) == "Unknown":
        fallback_mentions = list(STRATEGY_LABELS) + [
            "ProvidingSuggestions",
            "ReflectionofFeelings",
            "Reassurance",
            "Restatement",
        ]
        for label in fallback_mentions:
            if re.search(rf"\b{re.escape(label)}\b", raw, flags=re.IGNORECASE):
                strategy = canonical_strategy_label(label)
                break

    strategy = canonical_strategy_label(strategy)
    if strategy_scores:
        top_strategy = max(strategy_scores.items(), key=lambda x: x[1])[0]
        if strategy == "Unknown":
            strategy = top_strategy
        elif strategy != top_strategy:
            # Enforce score-consistent strategy choice to reduce format drift impact.
            strategy = top_strategy

    return {
        "reason": reason,
        "strategy": strategy,
        "strategy_scores": strategy_scores,
        "final_reason": final_reason,
    }


def parsed_output_is_complete(parsed: Dict[str, Any]) -> bool:
    strategy = canonical_strategy_label(str(parsed.get("strategy", "")))
    reason = (parsed.get("reason") or "").strip()
    scores = parsed.get("strategy_scores") or {}
    if reason.lower() == "<think>":
        return False
    if strategy == "Unknown":
        return False
    if len(scores) < 5:
        return False
    return bool(reason)


def compute_metrics(gold: List[str], pred: List[str], labels: List[str]) -> Dict[str, Any]:
    confusion = {g: {p: 0 for p in labels} for g in labels}
    invalid_pred_by_gold: Dict[str, int] = Counter()
    invalid_gold = 0

    for g, p in zip(gold, pred):
        if g not in confusion:
            invalid_gold += 1
            continue
        if p not in confusion[g]:
            invalid_pred_by_gold[g] += 1
            continue
        confusion[g][p] += 1

    total = len(gold)
    accuracy = sum(confusion[l][l] for l in labels) / total if total else 0.0

    per_class = {}
    macro_f1 = 0.0
    weighted_f1 = 0.0
    supports = 0

    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[g][label] for g in labels if g != label)
        fn = sum(confusion[label][p] for p in labels if p != label) + int(invalid_pred_by_gold.get(label, 0))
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

    macro_f1 = macro_f1 / len(labels) if labels else 0.0
    weighted_f1 = weighted_f1 / supports if supports else 0.0

    return {
        "sample_count": total,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "invalid_gold_count": invalid_gold,
        "invalid_prediction_count": int(sum(invalid_pred_by_gold.values())),
        "per_class": per_class,
        "gold_distribution": dict(Counter(gold)),
        "pred_distribution": dict(Counter(p if p in labels else "InvalidPrediction" for p in pred)),
    }


def build_summary_text(metrics: Dict[str, Any]) -> str:
    lines = [
        f"sample_count: {metrics['sample_count']}",
        f"accuracy: {metrics['accuracy']:.4f}",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reason + strategy pipeline with COMET and HEAL for framework dataset")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--qwen-path", type=Path, default=DEFAULT_QWEN_PATH)
    parser.add_argument("--comet-path", type=Path, default=DEFAULT_COMET_PATH)
    parser.add_argument("--heal-root", type=Path, default=DEFAULT_HEAL_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--disable-parse-retry", action="store_true")
    parser.add_argument("--disable-comet", action="store_true")
    parser.add_argument("--disable-heal", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.log_dir)

    run_tag = f"strategy_reason_{timestamp()}"
    log_path = args.log_dir / f"{run_tag}.log"
    output_jsonl = args.output_dir / f"{run_tag}.jsonl"
    metrics_json = args.output_dir / f"{run_tag}_metrics.json"
    summary_txt = args.output_dir / f"{run_tag}_summary.txt"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        ],
    )
    logger = logging.getLogger("strategy_reason_pipeline")

    logger.info("Loading samples from %s", args.data_path)
    samples = load_strategy_samples(args.data_path)
    if args.limit is not None:
        samples = samples[: args.limit]

    logger.info("Sample count=%d", len(samples))
    logger.info("Gold distribution=%s", dict(Counter(sample.gold_strategy for sample in samples)))

    model = QwenReasonStrategyModel(
        model_path=args.qwen_path,
        enable_thinking=not args.disable_thinking,
        max_new_tokens=args.max_new_tokens,
    )
    comet = CometGenerator(args.comet_path)
    heal = HealRetriever(args.heal_root)

    if args.disable_comet:
        logger.info("COMET disabled by flag")
    else:
        logger.info("COMET available=%s", comet.is_available())

    if args.disable_heal:
        logger.info("HEAL disabled by flag")
    else:
        logger.info("HEAL available=%s", heal.is_available())

    gold_labels: List[str] = []
    pred_labels: List[str] = []

    with output_jsonl.open("w", encoding="utf-8") as fout:
        for sample in tqdm(samples, desc="Reason+Strategy inference"):
            head = build_comet_head(sample)
            comet_facts = []
            if (not args.disable_comet) and comet.is_available():
                comet_facts = comet.generate(head, COMET_RELATIONS)

            query = f"utterance: {sample.seeker_text} [SEP] emotion: {sample.emotion_label} [SEP] "
            query += " [SEP] ".join(f"{f.get('relation')}: {f.get('tail')}" for f in comet_facts[:8])
            heal_result: Dict[str, Any] = {"top_stressors": [], "top_expectations": [], "top_responses": []}
            if (not args.disable_heal) and heal.is_available():
                heal_result = heal.retrieve(query)

            prompt = build_prompt(sample, comet_facts=comet_facts, heal_result=heal_result)
            raw_output = model.generate(prompt)
            thinking = extract_thinking(raw_output)
            parsed = parse_model_output(raw_output)

            used_retry = False
            retry_output = ""
            if (not args.disable_parse_retry) and (not parsed_output_is_complete(parsed)):
                retry_prompt = (
                    prompt
                    + "\nIMPORTANT: Output ONLY the required final format fields. "
                    + "Do not output <think> tags or free-form analysis."
                )
                retry_output = model.generate(retry_prompt, enable_thinking_override=False)
                retry_parsed = parse_model_output(retry_output)
                if parsed_output_is_complete(retry_parsed):
                    raw_output = retry_output
                    parsed = retry_parsed
                    thinking = ""
                    used_retry = True

            pred_strategy = parsed["strategy"]
            gold_strategy = sample.gold_strategy

            gold_labels.append(gold_strategy)
            pred_labels.append(pred_strategy)

            record = {
                "dialog_id": sample.dialog_id,
                "turn_id": sample.turn_id,
                "turn_index": sample.turn_index,
                "seeker_text": sample.seeker_text,
                "emotion_label": sample.emotion_label,
                "emotion_source": "dataset.emotional label",
                "reason": parsed["reason"],
                "final_reason": parsed.get("final_reason", ""),
                "pred_strategy": pred_strategy,
                "strategy_scores": parsed.get("strategy_scores", {}),
                "gold_strategy": gold_strategy,
                # "prompt": prompt,
                # "model_thinking": thinking,
                "raw_output": raw_output,
                "retry_used": used_retry,
                "retry_raw_output": retry_output,
                "commonsense": comet_facts,
                "heal_retrieval": heal_result,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

            logger.info(
                "dialog=%s turn=%s emotion=%s pred=%s gold=%s",
                sample.dialog_id,
                sample.turn_id,
                sample.emotion_label,
                pred_strategy,
                gold_strategy,
            )
            logger.info("sample=%s emotion_source=%s", f"{sample.dialog_id}/{sample.turn_id}", "dataset.emotional label")
            logger.info("sample=%s COMET facts=%s", f"{sample.dialog_id}/{sample.turn_id}", json.dumps(comet_facts, ensure_ascii=False))
            logger.info("sample=%s HEAL retrieval=%s", f"{sample.dialog_id}/{sample.turn_id}", json.dumps(heal_result, ensure_ascii=False))
            logger.info("sample=%s prompt=\n%s", f"{sample.dialog_id}/{sample.turn_id}", prompt)
            logger.info("sample=%s model_thinking=\n%s", f"{sample.dialog_id}/{sample.turn_id}", thinking if thinking else "<empty>")
            logger.info("sample=%s model_raw_output=\n%s", f"{sample.dialog_id}/{sample.turn_id}", raw_output)
            logger.info("sample=%s retry_used=%s", f"{sample.dialog_id}/{sample.turn_id}", used_retry)
            if retry_output:
                logger.info("sample=%s retry_raw_output=\n%s", f"{sample.dialog_id}/{sample.turn_id}", retry_output)
            logger.info("sample=%s parsed_output=%s", f"{sample.dialog_id}/{sample.turn_id}", json.dumps({
                "reason": parsed.get("reason", ""),
                "final_reason": parsed.get("final_reason", ""),
                "strategy_scores": parsed.get("strategy_scores", {}),
                "pred_strategy": pred_strategy,
                "gold_strategy": gold_strategy,
            }, ensure_ascii=False))

    metrics = compute_metrics(gold_labels, pred_labels, STRATEGY_LABELS)
    payload = {
        "mode": "reason_strategy_with_comet_heal",
        "data_path": str(args.data_path),
        "qwen_path": str(args.qwen_path),
        "comet_path": str(args.comet_path),
        "heal_root": str(args.heal_root),
        "log_path": str(log_path),
        "output_jsonl": str(output_jsonl),
        "metrics": metrics,
    }

    metrics_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_text = build_summary_text(metrics)
    summary_txt.write_text(summary_text, encoding="utf-8")

    logger.info("macro_f1=%.4f weighted_f1=%.4f", metrics["macro_f1"], metrics["weighted_f1"])
    logger.info("output_jsonl=%s", output_jsonl)
    logger.info("metrics_json=%s", metrics_json)
    logger.info("summary_txt=%s", summary_txt)


if __name__ == "__main__":
    main()
