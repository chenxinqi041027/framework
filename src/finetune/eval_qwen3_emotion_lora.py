import argparse
import json
import sys
from pathlib import Path

from datasets import Dataset
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

lora_path = Path("/data2/xqchen/framework/finetuned_model/qwen3-8b_lora_r64_a128_d0.05_lr5e-05_ep2.0_bs1_ga8_ml1024_ht6_20260313_115616")

CURRENT_DIR = Path(__file__).resolve().parent
EMOTION_DIR = CURRENT_DIR.parent / "emotion"
if str(EMOTION_DIR) not in sys.path:
    sys.path.append(str(EMOTION_DIR))

from common import (  # noqa: E402
    DEFAULT_DATA_PATH,
    DEFAULT_LOG_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    LABELS,
    build_summary_text,
    ensure_dir,
    generate_batch_responses,
    load_seeker_samples,
    normalize_label,
    summarize_metrics,
    timestamp,
    write_json,
    write_text,
)


def build_prompt(sample, history_turns: int) -> str:
    history = "\n".join(sample.history_text.splitlines()[-history_turns:])
    label_text = ", ".join(LABELS)
    return (
        "You are an expert emotion classification model for psychotherapy dialogues.\n"
        "Classify the current Seeker utterance into exactly one emotion label.\n"
        "Choose only one label from this list:\n"
        f"{label_text}\n\n"
        "Output only the label name and nothing else.\n\n"
        f"Psychotherapy: {sample.psychotherapy or 'Unknown'}\n"
        f"Topic: {sample.topic or 'Unknown'}\n"
        f"Background: {sample.background or 'Unknown'}\n\n"
        "Dialogue history up to the current Seeker utterance:\n"
        f"{history}\n\n"
        f"Current Seeker utterance: {sample.content}\n\n"
        "Emotion label:"
    )


def load_lora_model(base_model_path: Path, lora_path: Path):
    tokenizer = AutoTokenizer.from_pretrained(str(base_model_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_model_path),
        torch_dtype="auto",
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, str(lora_path))
    model.eval()
    return tokenizer, model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-8B + LoRA on framework emotion dataset")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--base-model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--lora-path", type=Path, default=lora_path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--history-turns", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--use-finetune-test-split",
        action="store_true",
        default=True,
        help="Reproduce finetune.py split from run_config.json and evaluate only the test split",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    return parser.parse_args()


def _read_finetune_config(lora_path: Path) -> dict:
    cfg_path = lora_path / "run_config.json"
    if not cfg_path.exists():
        return {}
    try:
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _select_test_split_samples(samples, seed: int, val_ratio: float, test_ratio: float):
    holdout_ratio = val_ratio + test_ratio
    if not (0.0 < val_ratio < 1.0) or not (0.0 < test_ratio < 1.0) or holdout_ratio >= 1.0:
        raise ValueError(
            f"Invalid split setting: val_ratio={val_ratio}, test_ratio={test_ratio}. Need 0<val,test<1 and val+test<1"
        )

    index_ds = Dataset.from_list([{"idx": i} for i in range(len(samples))])
    split_train_holdout = index_ds.train_test_split(
        test_size=holdout_ratio,
        seed=seed,
        shuffle=True,
    )
    holdout_ds = split_train_holdout["test"]

    val_fraction_in_holdout = val_ratio / holdout_ratio
    split_val_test = holdout_ds.train_test_split(
        test_size=(1.0 - val_fraction_in_holdout),
        seed=seed,
        shuffle=True,
    )
    test_indices = split_val_test["test"]["idx"]
    return [samples[i] for i in test_indices]


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.log_dir)

    lora_tag = args.lora_path.name.replace(" ", "_")
    run_tag = f"emotion_lora_eval_{lora_tag}_{timestamp()}"

    finetune_cfg = _read_finetune_config(args.lora_path)
    finetune_args = finetune_cfg.get("args", {}) if isinstance(finetune_cfg, dict) else {}

    data_path = args.data_path
    history_turns = args.history_turns
    seed = args.seed
    val_ratio = args.val_ratio
    test_ratio = args.test_ratio
    pre_split_limit = None

    if args.use_finetune_test_split and finetune_args:
        if finetune_args.get("data_path"):
            data_path = Path(str(finetune_args["data_path"]))
        if finetune_args.get("history_turns") is not None:
            history_turns = int(finetune_args["history_turns"])
        if finetune_args.get("seed") is not None:
            seed = int(finetune_args["seed"])
        if finetune_args.get("val_ratio") is not None:
            val_ratio = float(finetune_args["val_ratio"])
        if finetune_args.get("test_ratio") is not None:
            test_ratio = float(finetune_args["test_ratio"])
        if finetune_args.get("limit") is not None:
            pre_split_limit = int(finetune_args["limit"])

    all_samples = load_seeker_samples(data_path)
    if pre_split_limit is not None:
        all_samples = all_samples[:pre_split_limit]

    if args.use_finetune_test_split:
        samples = _select_test_split_samples(all_samples, seed=seed, val_ratio=val_ratio, test_ratio=test_ratio)
    else:
        samples = all_samples

    if args.limit is not None:
        samples = samples[: args.limit]

    tokenizer, model = load_lora_model(args.base_model_path, args.lora_path)

    log_path = args.log_dir / f"{run_tag}.jsonl"
    predictions = []

    with log_path.open("w", encoding="utf-8") as log_file:
        for start in tqdm(range(0, len(samples), args.batch_size), desc="Evaluating emotions (LoRA)"):
            batch_samples = samples[start : start + args.batch_size]
            prompts = [build_prompt(sample, history_turns=history_turns) for sample in batch_samples]

            raw_outputs = generate_batch_responses(
                tokenizer=tokenizer,
                model=model,
                prompts=prompts,
                enable_thinking=False,
                max_new_tokens=args.max_new_tokens,
            )

            for sample, prompt, raw_output in zip(batch_samples, prompts, raw_outputs):
                predicted_label = normalize_label(raw_output)
                predictions.append(predicted_label)

                log_file.write(
                    json.dumps(
                        {
                            "dialog_id": sample.dialog_id,
                            "turn_id": sample.turn_id,
                            "turn_index": sample.turn_index,
                            "content": sample.content,
                            "gold_labels": sample.gold_labels,
                            "primary_gold": sample.primary_gold,
                            "predicted_label": predicted_label,
                            "prompt": prompt,
                            "raw_output": raw_output,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    metrics = summarize_metrics(samples, predictions)
    payload = {
        "mode": "lora_eval",
        "split_mode": "finetune_test_split" if args.use_finetune_test_split else "all_samples",
        "base_model_path": str(args.base_model_path),
        "lora_path": str(args.lora_path),
        "data_path": str(data_path),
        "split_seed": seed,
        "split_val_ratio": val_ratio,
        "split_test_ratio": test_ratio,
        "history_turns": history_turns,
        "sample_count": len(samples),
        "labels": LABELS,
        "metrics": metrics,
        "log_path": str(log_path),
    }

    result_json_path = args.output_dir / f"{run_tag}_metrics.json"
    result_txt_path = args.output_dir / f"{run_tag}_summary.txt"
    write_json(result_json_path, payload)
    write_text(result_txt_path, build_summary_text(metrics))

    print(build_summary_text(metrics))
    print(f"log_path: {log_path}")
    print(f"result_json: {result_json_path}")
    print(f"result_txt: {result_txt_path}")


if __name__ == "__main__":
    main()
