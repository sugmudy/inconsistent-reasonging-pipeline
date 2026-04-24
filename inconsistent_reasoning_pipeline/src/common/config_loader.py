"""
作用：让你后面所有实验都通过 yaml 配置控制，不用一遍遍改 Python 代码。
"""


from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"配置文件格式错误，顶层必须是 dict: {path}")

    return config


def require_key(config: dict, key: str) -> Any:
    if key not in config:
        raise KeyError(f"配置缺少必要字段: {key}")
    return config[key]