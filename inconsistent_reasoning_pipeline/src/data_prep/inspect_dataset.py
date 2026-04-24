"""
作用：检查展开后的样本数量、pair 完整性、question/answer 长度等。
这是最基本的 sanity check。

"""


from statistics import mean
from typing import Any


def inspect_expanded_dataset(
    expanded_items: list[dict[str, Any]],
    pair_index: dict[str, Any],
) -> dict[str, Any]:
    if not expanded_items:
        return {
            "item_count": 0,
            "pair_count": 0,
            "chosen_count": 0,
            "rejected_count": 0,
            "avg_question_char_len": 0.0,
            "avg_answer_char_len": 0.0,
        }

    chosen_count = sum(1 for x in expanded_items if x["side"] == "chosen")
    rejected_count = sum(1 for x in expanded_items if x["side"] == "rejected")

    question_lens = [len(str(x["question"])) for x in expanded_items]
    answer_lens = [len(str(x["gold_answer"])) for x in expanded_items]

    stats = {
        "item_count": len(expanded_items),
        "pair_count": len(pair_index),
        "chosen_count": chosen_count,
        "rejected_count": rejected_count,
        "avg_question_char_len": round(mean(question_lens), 2),
        "avg_answer_char_len": round(mean(answer_lens), 2),
        "max_question_char_len": max(question_lens),
        "min_question_char_len": min(question_lens),
        "max_answer_char_len": max(answer_lens),
        "min_answer_char_len": min(answer_lens),
    }
    return stats