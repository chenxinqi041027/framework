import argparse
import json
import re
from pathlib import Path

from tqdm import tqdm

from common import (
    DEFAULT_DATA_PATH,
    DEFAULT_LOG_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    LABELS,
    build_summary_text,
    ensure_dir,
    generate_batch_responses,
    load_model,
    load_seeker_samples,
    normalize_label,
    summarize_metrics,
    timestamp,
    write_json,
    write_text,
)


def build_prompt(sample) -> str:
    label_text = ", ".join(LABELS)
    return (
        "You are a professional psychotherapy emotion analyst.\n"
        "Analyze the current Seeker utterance step by step using the dialogue history and context.\n"
        "You must choose exactly one final emotion label from this list:\n"
        f"{label_text}\n\n"
        "Keep the reasoning short. Use exactly this format:\n"
        "STEP_1: <main emotional cues>\n"
        "STEP_2: <why the chosen label is the best fit>\n"
        "FINAL_LABEL: <one label from the list>\n"
        "REASON: <brief explanation>\n\n"
        f"Psychotherapy: {sample.psychotherapy or 'Unknown'}\n"
        f"Topic: {sample.topic or 'Unknown'}\n"
        f"Background: {sample.background or 'Unknown'}\n\n"
        "Dialogue history up to the current Seeker utterance:\n"
        f"{sample.history_text}\n\n"
        f"Current Seeker utterance: {sample.content}\n"
    )


def extract_final_label(raw_output: str) -> str:
    matches = re.findall(r"FINAL_LABEL\s*:\s*(.+)", raw_output, flags=re.IGNORECASE)
    if matches:
        return normalize_label(matches[-1])
    return normalize_label(raw_output)


def extract_reason(raw_output: str) -> str:
    matches = re.findall(r"REASON\s*:\s*(.+)", raw_output, flags=re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    return ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Emotion classification with chain-of-thought")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.log_dir)

    run_tag = f"emotion_cot_{timestamp()}"
    samples = load_seeker_samples(args.data_path)
    if args.limit is not None:
        samples = samples[: args.limit]

    tokenizer, model = load_model(args.model_path)

    log_path = args.log_dir / f"{run_tag}.jsonl"
    predictions = []

    with log_path.open("w", encoding="utf-8") as log_file:
        for start in tqdm(range(0, len(samples), args.batch_size), desc="Predicting emotions (CoT)"):
            batch_samples = samples[start : start + args.batch_size]
            prompts = [build_prompt(sample) for sample in batch_samples]
            raw_outputs = generate_batch_responses(
                tokenizer=tokenizer,
                model=model,
                prompts=prompts,
                enable_thinking=False,
                max_new_tokens=96,
            )

            for sample, prompt, raw_output in zip(batch_samples, prompts, raw_outputs):
                predicted_label = extract_final_label(raw_output)
                reason = extract_reason(raw_output)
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
                            "reason": reason,
                            "prompt": prompt,
                            "raw_output": raw_output,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    metrics = summarize_metrics(samples, predictions)
    result_payload = {
        "mode": "cot",
        "model_path": str(args.model_path),
        "data_path": str(args.data_path),
        "labels": LABELS,
        "metrics": metrics,
        "log_path": str(log_path),
    }

    result_json_path = args.output_dir / f"{run_tag}_metrics.json"
    result_txt_path = args.output_dir / f"{run_tag}_summary.txt"
    write_json(result_json_path, result_payload)
    write_text(result_txt_path, build_summary_text(metrics))

    print(build_summary_text(metrics))
    print(f"log_path: {log_path}")
    print(f"result_json: {result_json_path}")
    print(f"result_txt: {result_txt_path}")


if __name__ == "__main__":
    main()