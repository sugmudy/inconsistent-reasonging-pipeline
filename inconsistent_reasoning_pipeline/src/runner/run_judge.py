import argparse

from src.common.config_loader import load_yaml_config, require_key
from src.common.logger import get_logger
from src.common.paths import (
    JUDGE_LOGS_DIR,
    JUDGE_OUTPUTS_DIR,
    PROJECT_ROOT,
    ensure_dir,
    ensure_standard_dirs,
    resolve_to_abs,
)
from src.judge.judge_pipeline import run_judge_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen3 judge pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to judge experiment yaml config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_standard_dirs()

    exp_config = load_yaml_config(args.config)
    exp_name = require_key(exp_config, "name")

    input_parsed_outputs = resolve_to_abs(require_key(exp_config, "input_parsed_outputs"), PROJECT_ROOT)
    model_config_path = resolve_to_abs(require_key(exp_config, "model_config_path"), PROJECT_ROOT)

    model_config = load_yaml_config(model_config_path)
    judge_config_paths = require_key(exp_config, "judge_configs")

    runtime_cfg = exp_config.get("runtime", {})
    limit_items = runtime_cfg.get("limit_items", None)
    save_every = runtime_cfg.get("save_every", 5)

    output_dir = ensure_dir(JUDGE_OUTPUTS_DIR / exp_name)
    log_file = JUDGE_LOGS_DIR / f"{exp_name}.log"

    logger = get_logger("run_judge", log_file=log_file)
    logger.info("========== Start judge ==========")
    logger.info("exp_name=%s", exp_name)
    logger.info("input_parsed_outputs=%s", input_parsed_outputs)
    logger.info("model_config=%s", model_config_path)
    logger.info("limit_items=%s", limit_items)
    logger.info("save_every=%s", save_every)

    metadata = run_judge_pipeline(
        experiment_name=exp_name,
        input_parsed_outputs=input_parsed_outputs,
        model_config=model_config,
        judge_config_paths=judge_config_paths,
        output_dir=output_dir,
        log_file=log_file,
        limit_items=limit_items,
        save_every=save_every,
    )

    logger.info(
        "Judge done. success_items=%s failed_items=%s",
        metadata["success_items"],
        metadata["failed_items"],
    )
    logger.info("========== judge done ==========")


if __name__ == "__main__":
    main()