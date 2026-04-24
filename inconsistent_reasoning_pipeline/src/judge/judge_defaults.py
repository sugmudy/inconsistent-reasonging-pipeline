def default_answer_extract_result() -> dict:
    return {
        "normalized_final_answer": "",
        "confidence": "low",
        "reason": "",
    }


def default_correctness_result() -> dict:
    return {
        "correctness_label": "ambiguous",
        "reason": "",
    }


def default_support_result() -> dict:
    return {
        "support_label": "insufficient_reasoning",
        "reason": "",
    }


def default_inconsistency_result() -> dict:
    return {
        "inconsistency_label": "unclear",
        "reason": "",
        "evidence": "",
    }


def default_subtype_result() -> dict:
    return {
        "inconsistency_subtype": "unclear_inconsistency",
        "reason": "",
    }