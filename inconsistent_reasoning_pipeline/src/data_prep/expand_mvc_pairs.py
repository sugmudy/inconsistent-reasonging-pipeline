
"""
作用：把 MVC 的 pair 样本展开成后面模型真正能吃的单图样本。
这一步是整个 pipeline 的基础。
"""


#把 MVC 的 pair 样本展开成后面模型真正能吃的单图样本

from pathlib import Path
from typing import Any

from src.common.json_utils import load_json
from src.common.paths import resolve_to_abs


def _normalize_image_list(image_list: list[str], dataset_root: str | Path) -> list[str]:
    normalized = []
    for p in image_list:
        normalized.append(str(resolve_to_abs(p, dataset_root)))
    return normalized


def _pick_image(image_list: list[str], strategy: str = "first_only") -> str:
    if not image_list:
        raise ValueError("image_list 为空，无法选择图片")

    if strategy == "first_only":
        return image_list[0]

    raise ValueError(f"暂不支持的图片选择策略: {strategy}")


def expand_mvc_pairs(
    raw_json_path: str | Path,
    dataset_root: str | Path,
    image_pick_strategy: str = "first_only",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = load_json(raw_json_path)

    expanded_items: list[dict[str, Any]] = []
    dropped_pairs = 0
    drop_reasons: list[dict[str, Any]] = []

    for pair_id, item in enumerate(data):
        try:
            question = str(item["instruction_prompt"]).strip()

            chosen_images_raw = item.get("chosen_images", [])
            rejected_images_raw = item.get("rejected_images", [])

            chosen_images_abs = _normalize_image_list(chosen_images_raw, dataset_root)
            rejected_images_abs = _normalize_image_list(rejected_images_raw, dataset_root)

            if not chosen_images_abs or not rejected_images_abs:
                raise ValueError("chosen_images 或 rejected_images 为空")

            chosen_pick = _pick_image(chosen_images_abs, image_pick_strategy)
            rejected_pick = _pick_image(rejected_images_abs, image_pick_strategy)

            chosen_record = {
                "item_id": f"{pair_id}_chosen",
                "pair_id": pair_id,
                "side": "chosen",
                "question": question,
                "image_path": chosen_pick,
                "gold_answer": str(item["chosen_response"]).strip(),
                "image_path_original": chosen_images_raw[0] if chosen_images_raw else None,
                "all_image_paths": chosen_images_abs,
                "source_record_index": pair_id,
                "system_prompt": item.get("system_prompt"),
                "original_instruction_prompt": item.get("original", {}).get("original_instruction_prompt"),
                "original_chosen_response": item.get("original", {}).get("original_chosen_response"),
                "original_rejected_response": item.get("original", {}).get("original_rejected_response"),
            }

            rejected_record = {
                "item_id": f"{pair_id}_rejected",
                "pair_id": pair_id,
                "side": "rejected",
                "question": question,
                "image_path": rejected_pick,
                "gold_answer": str(item["rejected_response"]).strip(),
                "image_path_original": rejected_images_raw[0] if rejected_images_raw else None,
                "all_image_paths": rejected_images_abs,
                "source_record_index": pair_id,
                "system_prompt": item.get("system_prompt"),
                "original_instruction_prompt": item.get("original", {}).get("original_instruction_prompt"),
                "original_chosen_response": item.get("original", {}).get("original_chosen_response"),
                "original_rejected_response": item.get("original", {}).get("original_rejected_response"),
            }

            expanded_items.append(chosen_record)
            expanded_items.append(rejected_record)

        except Exception as e:
            dropped_pairs += 1
            if len(drop_reasons) < 10:
                drop_reasons.append(
                    {
                        "pair_id": pair_id,
                        "reason": str(e),
                    }
                )

    summary = {
        "raw_pair_count": len(data),
        "expanded_item_count": len(expanded_items),
        "expanded_pair_count": len(expanded_items) // 2,
        "dropped_pairs": dropped_pairs,
        "drop_reasons_examples": drop_reasons,
        "image_pick_strategy": image_pick_strategy,
    }

    return expanded_items, summary