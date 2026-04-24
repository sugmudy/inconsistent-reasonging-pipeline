"""
作用：先检查原始 MVC 数据本身有没有字段问题、路径问题。
虽然你已经筛过缺图，但这一步仍然很必要，因为我们现在还要处理相对路径转绝对路径这个问题。
"""

from pathlib import Path
from typing import Any

from src.common.json_utils import load_json
from src.common.paths import resolve_to_abs


REQUIRED_FIELDS = [
    "instruction_prompt",
    "chosen_images",
    "rejected_images",
    "chosen_response",
    "rejected_response",
]


def check_raw_dataset(raw_json_path: str | Path, dataset_root: str | Path) -> dict[str, Any]:
    raw_json_path = Path(raw_json_path)
    dataset_root = Path(dataset_root)

    data = load_json(raw_json_path)
    if not isinstance(data, list):
        raise ValueError(f"原始数据必须是 list，但当前类型不是 list: {raw_json_path}")

    total_records = len(data)
    missing_field_records = 0
    invalid_image_records = 0
    total_chosen_images = 0
    total_rejected_images = 0

    bad_field_examples: list[dict] = []
    bad_image_examples: list[dict] = []

    for idx, item in enumerate(data):
        missing_fields = [field for field in REQUIRED_FIELDS if field not in item]
        if missing_fields:
            missing_field_records += 1
            if len(bad_field_examples) < 5:
                bad_field_examples.append(
                    {
                        "record_index": idx,
                        "missing_fields": missing_fields,
                    }
                )
            continue

        chosen_images = item.get("chosen_images", [])
        rejected_images = item.get("rejected_images", [])
        total_chosen_images += len(chosen_images)
        total_rejected_images += len(rejected_images)

        all_images = chosen_images + rejected_images
        invalid_paths = []
        for img_path in all_images:
            abs_path = resolve_to_abs(img_path, dataset_root)
            if not abs_path.exists():
                invalid_paths.append(
                    {
                        "original_path": img_path,
                        "resolved_abs_path": str(abs_path),
                    }
                )

        if invalid_paths:
            invalid_image_records += 1
            if len(bad_image_examples) < 5:
                bad_image_examples.append(
                    {
                        "record_index": idx,
                        "invalid_paths": invalid_paths,
                    }
                )

    summary = {
        "raw_json_path": str(raw_json_path),
        "dataset_root": str(dataset_root),
        "total_records": total_records,
        "missing_field_records": missing_field_records,
        "invalid_image_records": invalid_image_records,
        "total_chosen_images": total_chosen_images,
        "total_rejected_images": total_rejected_images,
        "bad_field_examples": bad_field_examples,
        "bad_image_examples": bad_image_examples,
    }
    return summary