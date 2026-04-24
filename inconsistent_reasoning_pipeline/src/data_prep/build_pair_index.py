
"""
作用：建立 chosen / rejected 的对应关系。
后面做 pair-level inconsistent reasoning 分析时就全靠它。
"""

from collections import defaultdict
from typing import Any


def build_pair_index(expanded_items: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    grouped: dict[int, dict[str, Any]] = defaultdict(dict)

    for item in expanded_items:
        pair_id = int(item["pair_id"])
        side = item["side"]

        grouped[pair_id][side] = {
            "item_id": item["item_id"],
            "image_path": item["image_path"],
            "gold_answer": item["gold_answer"],
            "question": item["question"],
        }

    pair_index: dict[str, Any] = {}
    incomplete_pairs = []

    for pair_id in sorted(grouped.keys()):
        record = grouped[pair_id]
        if "chosen" not in record or "rejected" not in record:
            incomplete_pairs.append(pair_id)
            continue

        pair_index[str(pair_id)] = {
            "pair_id": pair_id,
            "question": record["chosen"]["question"],
            "chosen_item_id": record["chosen"]["item_id"],
            "rejected_item_id": record["rejected"]["item_id"],
            "chosen_image_path": record["chosen"]["image_path"],
            "rejected_image_path": record["rejected"]["image_path"],
            "chosen_gold_answer": record["chosen"]["gold_answer"],
            "rejected_gold_answer": record["rejected"]["gold_answer"],
        }

    summary = {
        "pair_count": len(pair_index),
        "incomplete_pairs": incomplete_pairs,
        "incomplete_pair_count": len(incomplete_pairs),
    }

    return pair_index, summary