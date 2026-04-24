
"""
作用：按 pair 抽样，而不是按单条 item 抽样。
这个非常关键，因为如果你随机抽单条 item，就会破坏反事实配对关系。
"""

import random
from typing import Any


def sample_expanded_items_by_pair(
    expanded_items: list[dict[str, Any]],
    enabled: bool,
    pair_sample_size: int | None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[int], dict[str, Any]]:
    pair_ids = sorted({int(item["pair_id"]) for item in expanded_items})
    total_pairs = len(pair_ids)

    if not enabled or pair_sample_size is None or pair_sample_size >= total_pairs:
        sampled_pair_ids = pair_ids
    else:
        rng = random.Random(seed)
        sampled_pair_ids = sorted(rng.sample(pair_ids, pair_sample_size))

    sampled_pair_id_set = set(sampled_pair_ids)

    sampled_items = [
        item for item in expanded_items
        if int(item["pair_id"]) in sampled_pair_id_set
    ]

    # 保证输出顺序稳定：pair_id 升序，chosen 在前，rejected 在后
    side_order = {"chosen": 0, "rejected": 1}
    sampled_items.sort(key=lambda x: (int(x["pair_id"]), side_order.get(x["side"], 99)))

    summary = {
        "sampling_enabled": enabled,
        "requested_pair_sample_size": pair_sample_size,
        "actual_sampled_pair_count": len(sampled_pair_ids),
        "actual_sampled_item_count": len(sampled_items),
        "seed": seed,
    }

    return sampled_items, sampled_pair_ids, summary