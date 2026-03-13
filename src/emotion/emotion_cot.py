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
        "Classify the current Seeker utterance into exactly one emotion label.\n"
        "Think step by step internally, then output only the final label.\n"
        "You must choose exactly one emotion label from this list:\n"
        f"{label_text}\n\n"
        "Output constraints:\n"
        "1) If multiple emotions appear, choose the dominant one in the current utterance.\n"
        "2) Use Unknown only when there is no clear emotional evidence.\n"
        "3) Output only one label token from the list with no extra words.\n\n"
        f"Current Seeker utterance: {sample.content}\n"
    )


def extract_final_label(raw_output: str) -> str:
    # Handle responses that may include visible think blocks.
    think_closed = re.split(r"</think>", raw_output, flags=re.IGNORECASE)
    candidate_region = think_closed[-1] if len(think_closed) > 1 else raw_output
    lines = [line.strip() for line in candidate_region.splitlines() if line.strip()]
    if lines:
        candidate = normalize_label(lines[-1])
        if candidate != "Unknown":
            return candidate

    fallback = normalize_label(candidate_region)
    if fallback != "Unknown":
        return fallback

    return normalize_label(raw_output)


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
                enable_thinking=True,
                max_new_tokens=64,
            )

            for sample, prompt, raw_output in zip(batch_samples, prompts, raw_outputs):
                predicted_label = extract_final_label(raw_output)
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