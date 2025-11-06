import re
from typing import Tuple, List, Dict
import numpy as np

try:
	from transformers import AutoTokenizer  # type: ignore
	except Exception:
	AutoTokenizer = None  # type: ignore


_whitespace_re = re.compile(r"\s+")


def clean_text(text: str) -> str:
	text = text or ""
	text = text.replace("\r", " ")
	text = text.replace("\n", " ")
	text = text.lower()
	text = _whitespace_re.sub(" ", text).strip()
	return text


def tokenize_text(text: str, max_length: int = 256) -> Tuple[List[str], Dict[str, np.ndarray]]:
	# If HF tokenizer available, use it; else simple split
	if AutoTokenizer is not None:
		tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
		enc = tokenizer(
			text,
			max_length=max_length,
			padding="max_length",
			truncation=True,
			return_tensors="np",
		)
		tokens = tokenizer.tokenize(text)[:max_length]
		inputs = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
		return tokens, inputs
	words = text.split()
	ids = [min(30521, 100 + i) for i, _ in enumerate(words[:max_length])]  # fake ids
	pad_len = max(0, max_length - len(ids))
	ids = ids + [0] * pad_len
	attn = [1] * (max_length - pad_len) + [0] * pad_len
	inputs = {
		"input_ids": np.array([ids], dtype=np.int64),
		"attention_mask": np.array([attn], dtype=np.int64),
		"length": len(words),
	}
	return words[:max_length], inputs
