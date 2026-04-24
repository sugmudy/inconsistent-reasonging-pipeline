
"""
作用：把前面所有步骤串起来，一键跑完第一阶段数据准备。
"""

import argparse
from pathlib import Path

from src.common.config_loader import load_yaml_config, require_key
from src.common.json_utils import save_json, save_jsonl
from src.common.logger import get_logger
from src.common.paths import (
    CACHE_DATA_DIR,
    PREPARED_OUTPUTS_DIR,
    PREPARE_LOGS_DIR,
    PROCESSED_DATA_DIR,
    SAMPLED_DATA_DIR,
    ensure_dir,
    ensure_standard_dirs,
)
from src.data_prep.build_pair_index import build_pair_index
from src.data_prep.check_dataset import check_raw_dataset
from src.data_prep.expand_mvc_pairs import expand_mvc_pairs
from src.data_prep.inspect_dataset import inspect_expanded_dataset
from src.data_prep.sample_dataset import sample_expanded_items_by_pair


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare MVC dataset for inconsistent reasoning pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to dataset yaml config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_standard_dirs()

    config = load_yaml_config(args.config)

    dataset_name = require_key(config, "name")
    raw_json_path = require_key(config, "raw_json_path")
    dataset_root = require_key(config, "dataset_root")
    output_prefix = require_key(config, "output_prefix")

    sampling_cfg = config.get("sampling", {})
    expansion_cfg = config.get("expansion", {})

    sampling_enabled = sampling_cfg.get("enabled", False)
    pair_sample_size = sampling_cfg.get("pair_sample_size", None)
    seed = sampling_cfg.get("seed", 42)

    image_pick_strategy = expansion_cfg.get("image_pick_strategy", "first_only")

    log_file = PREPARE_LOGS_DIR / f"{dataset_name}.log"
    logger = get_logger("run_prepare_data", log_file=log_file)

    logger.info("========== Start prepare_data ==========")
    logger.info("dataset_name=%s", dataset_name)
    logger.info("raw_json_path=%s", raw_json_path)
    logger.info("dataset_root=%s", dataset_root)
    logger.info("output_prefix=%s", output_prefix)

    # 1. 检查原始数据
    logger.info("Step 1/5: checking raw dataset...")
    raw_summary = check_raw_dataset(raw_json_path, dataset_root)
    save_json(raw_summary, CACHE_DATA_DIR / f"{dataset_name}_raw_check_summary.json")
    logger.info("Raw dataset checked. total_records=%s", raw_summary["total_records"])

    # 2. 展开 pair -> 单图样本
    logger.info("Step 2/5: expanding mvc pairs...")
    expanded_items, expand_summary = expand_mvc_pairs(
        raw_json_path=raw_json_path,
        dataset_root=dataset_root,
        image_pick_strategy=image_pick_strategy,
    )
    logger.info(
        "Expanded finished. expanded_pair_count=%s, expanded_item_count=%s",
        expand_summary["expanded_pair_count"],
        expand_summary["expanded_item_count"],
    )

    # 3. 采样（如果需要）
    logger.info("Step 3/5: sampling dataset...")
    sampled_items, sampled_pair_ids, sampling_summary = sample_expanded_items_by_pair(
        expanded_items=expanded_items,
        enabled=sampling_enabled,
        pair_sample_size=pair_sample_size,
        seed=seed,
    )
    logger.info(
        "Sampling finished. sampled_pair_count=%s, sampled_item_count=%s",
        sampling_summary["actual_sampled_pair_count"],
        sampling_summary["actual_sampled_item_count"],
    )

    # 4. 构建 pair index
    logger.info("Step 4/5: building pair index...")
    pair_index, pair_index_summary = build_pair_index(sampled_items)
    logger.info("Pair index finished. pair_count=%s", pair_index_summary["pair_count"])

    # 5. 数据集统计
    logger.info("Step 5/5: inspecting final dataset...")
    processed_stats = inspect_expanded_dataset(sampled_items, pair_index)
    logger.info("Inspect finished. item_count=%s", processed_stats["item_count"])

    # 输出路径
    final_jsonl_path = PROCESSED_DATA_DIR / f"{output_prefix}.jsonl"
    final_pair_index_path = PROCESSED_DATA_DIR / f"{output_prefix}_pair_index.json"
    final_sampled_pair_ids_path = SAMPLED_DATA_DIR / f"{dataset_name}_pair_ids.json"

    prepared_output_dir = PREPARED_OUTPUTS_DIR / dataset_name
    ensure_dir(prepared_output_dir)

    prepare_summary = {
        "dataset_name": dataset_name,
        "config_path": str(args.config),
        "raw_summary": raw_summary,
        "expand_summary": expand_summary,
        "sampling_summary": sampling_summary,
        "pair_index_summary": pair_index_summary,
        "processed_stats": processed_stats,
        "final_outputs": {
            "jsonl": str(final_jsonl_path),
            "pair_index_json": str(final_pair_index_path),
            "sampled_pair_ids_json": str(final_sampled_pair_ids_path),
        },
    }

    save_jsonl(sampled_items, final_jsonl_path)
    save_json(pair_index, final_pair_index_path)
    save_json(sampled_pair_ids, final_sampled_pair_ids_path)
    save_json(prepare_summary, prepared_output_dir / "prepare_summary.json")

    logger.info("Saved processed jsonl to %s", final_jsonl_path)
    logger.info("Saved pair index to %s", final_pair_index_path)
    logger.info("Saved sampled pair ids to %s", final_sampled_pair_ids_path)
    logger.info("Saved prepare summary to %s", prepared_output_dir / "prepare_summary.json")
    logger.info("========== prepare_data done ==========")


if __name__ == "__main__":
    main()