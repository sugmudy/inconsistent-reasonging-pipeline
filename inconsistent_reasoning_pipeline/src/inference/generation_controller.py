def build_generation_kwargs(generation_config: dict, processor=None) -> dict:
    gen_cfg = generation_config.get("generate", {})

    kwargs = {
        "max_new_tokens": gen_cfg.get("max_new_tokens", 256),
        "do_sample": gen_cfg.get("do_sample", False),
    }

    if gen_cfg.get("temperature", None) is not None:
        kwargs["temperature"] = gen_cfg["temperature"]
    if gen_cfg.get("top_p", None) is not None:
        kwargs["top_p"] = gen_cfg["top_p"]
    if gen_cfg.get("top_k", None) is not None:
        kwargs["top_k"] = gen_cfg["top_k"]

    if processor is not None:
        tokenizer = processor.tokenizer
        pad_token_id = tokenizer.pad_token_id
        eos_token_id = tokenizer.eos_token_id
        if pad_token_id is None:
            pad_token_id = eos_token_id
        kwargs["pad_token_id"] = pad_token_id
        if eos_token_id is not None:
            kwargs["eos_token_id"] = eos_token_id

    return kwargs