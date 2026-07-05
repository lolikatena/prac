import yaml
from pathlib import Path


def load_config(config_path: str = "configs/config.yaml") -> dict:
    config_path = Path(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config
