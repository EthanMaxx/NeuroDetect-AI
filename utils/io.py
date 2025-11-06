from typing import Any, Dict
import os
import yaml


def ensure_dir(path: str) -> None:
	os.makedirs(path, exist_ok=True)


def load_yaml_config(path: str) -> Dict[str, Any]:
	try:
		with open(path, "r", encoding="utf-8") as f:
			return yaml.safe_load(f) or {}
	except FileNotFoundError:
		return {}
