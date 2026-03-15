import argparse
from pathlib import Path

from strategy_comet_heal_common import (  # type: ignore
    DEFAULT_DATA_PATH,
    DEFAULT_HEAL_DIR,
    DEFAULT_LOG_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    build_summary_text,
    run_strategy_pipeline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strategy prediction with COMET+HEAL evidence (CoT)")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--heal-dir", type=Path, default=DEFAULT_HEAL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--question-bias", type=float, default=0.50)
    parser.add_argument("--disable-thinking", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_json, result_txt, log_path, metrics = run_strategy_pipeline(
        use_cot=True,
        data_path=args.data_path,
        model_path=args.model_path,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        heal_dir=args.heal_dir,
        limit=args.limit,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        question_bias=args.question_bias,
        enable_thinking=not args.disable_thinking,
    )

    print(build_summary_text(metrics))
    print(f"log_path: {log_path}")
    print(f"result_json: {result_json}")
    print(f"result_txt: {result_txt}")


if __name__ == "__main__":
    main()
