import re


def _extract_strict_tag_content(text: str, open_tag: str, close_tag: str) -> str | None:
    pattern = re.escape(open_tag) + r"\s*(.*?)\s*" + re.escape(close_tag)
    match = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def _extract_after_open_tag(text: str, open_tag: str) -> str | None:
    """
    如果只有开标签，没有闭标签，则提取开标签后到文本末尾的内容。
    """
    pattern = re.escape(open_tag) + r"\s*(.*)"
    match = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def parse_vlm_output(raw_output: str, output_tags: dict) -> dict:
    reasoning_open = output_tags.get("reasoning_open", "<reasoning>")
    reasoning_close = output_tags.get("reasoning_close", "</reasoning>")
    answer_open = output_tags.get("answer_open", "<final_answer>")
    answer_close = output_tags.get("answer_close", "</final_answer>")

    # 1. 先严格匹配 reasoning
    reasoning_text = _extract_strict_tag_content(raw_output, reasoning_open, reasoning_close)

    # 2. 再严格匹配 final answer
    final_answer_text = _extract_strict_tag_content(raw_output, answer_open, answer_close)

    parse_notes = []

    # 3. 如果 final answer 严格匹配失败，但有开标签，则容错提取到文本末尾
    if final_answer_text is None and answer_open in raw_output:
        final_answer_text = _extract_after_open_tag(raw_output, answer_open)
        if final_answer_text:
            parse_notes.append("final_answer_missing_close_tag")

    # 4. reasoning 的闭标签一般你这里是有的，所以暂时不做太激进容错
    #    如果以后发现 reasoning 也经常缺闭标签，再补 reasoning fallback

    if reasoning_text and final_answer_text:
        if parse_notes:
            parse_status = "ok_with_fallback"
        else:
            parse_status = "ok"
    elif reasoning_text and not final_answer_text:
        parse_status = "missing_final_answer"
    elif not reasoning_text and final_answer_text:
        parse_status = "missing_reasoning"
    else:
        parse_status = "missing_both"

    return {
        "reasoning_text": reasoning_text,
        "final_answer_text": final_answer_text,
        "parse_status": parse_status,
        "parse_notes": parse_notes,
    }