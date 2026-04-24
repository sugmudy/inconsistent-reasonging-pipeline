import argparse
from pathlib import Path

from src.common.config_loader import load_yaml_config, require_key
from src.common.logger import get_logger
from src.common.paths import (
    INFERENCE_LOGS_DIR,
    INFERENCE_OUTPUTS_DIR,
    PROJECT_ROOT,
    ensure_dir,
    ensure_standard_dirs,
    resolve_to_abs,
)
from src.inference.run_vlm_batch import run_vlm_batch_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen2.5-VL inference experiment.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment yaml config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_standard_dirs()

    exp_config = load_yaml_config(args.config)
    exp_name = require_key(exp_config, "name")

    dataset_jsonl = resolve_to_abs(require_key(exp_config, "dataset_jsonl"), PROJECT_ROOT)

    model_config_path = resolve_to_abs(require_key(exp_config, "model_config_path"), PROJECT_ROOT)
    prompt_config_path = resolve_to_abs(require_key(exp_config, "prompt_config_path"), PROJECT_ROOT)
    generation_config_path = resolve_to_abs(require_key(exp_config, "generation_config_path"), PROJECT_ROOT)

    model_config = load_yaml_config(model_config_path)
    prompt_config = load_yaml_config(prompt_config_path)
    generation_config = load_yaml_config(generation_config_path)

    runtime_cfg = exp_config.get("runtime", {})
    limit_items = runtime_cfg.get("limit_items", None)
    save_every = runtime_cfg.get("save_every", 10)

    output_dir = ensure_dir(INFERENCE_OUTPUTS_DIR / exp_name)
    log_file = INFERENCE_LOGS_DIR / f"{exp_name}.log"

    logger = get_logger("run_inference", log_file=log_file)
    logger.info("========== Start inference ==========")
    logger.info("exp_name=%s", exp_name)
    logger.info("dataset_jsonl=%s", dataset_jsonl)
    logger.info("model_config=%s", model_config_path)
    logger.info("prompt_config=%s", prompt_config_path)
    logger.info("generation_config=%s", generation_config_path)
    logger.info("limit_items=%s", limit_items)
    logger.info("save_every=%s", save_every)

    metadata = run_vlm_batch_experiment(
        experiment_name=exp_name,
        dataset_jsonl_path=str(dataset_jsonl),
        model_config=model_config,
        prompt_config=prompt_config,
        generation_config=generation_config,
        output_dir=output_dir,
        log_file=log_file,
        limit_items=limit_items,
        save_every=save_every,
    )

    logger.info("Inference done. success_items=%s failed_items=%s", metadata["success_items"], metadata["failed_items"])
    logger.info("========== inference done ==========")


if __name__ == "__main__":
    main()