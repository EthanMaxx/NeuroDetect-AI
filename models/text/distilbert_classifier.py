from typing import Tuple, Any, Dict
import os
import numpy as np

try:
	import torch
	from transformers import AutoTokenizer, AutoModelForSequenceClassification
	except_import_error = None
except Exception as e:  # pragma: no cover
	except_import_error = e
	torch = None
	AutoTokenizer = None
	AutoModelForSequenceClassification = None


def load_model(model_dir: str) -> Tuple[Any, Any]:
	"""Load tokenizer/model from a registry dir if available; else fallback to HF base.
	If transformers/torch are not available, return None model and a simple tokenizer stub.
	"""
	if except_import_error is not None:
		return None, _SimpleTokenizer()

	model = None
	tokenizer = None
	if os.path.exists(model_dir) and os.path.isdir(model_dir):
		try:
			tokenizer = AutoTokenizer.from_pretrained(model_dir)
			model = AutoModelForSequenceClassification.from_pretrained(model_dir)
		except Exception:
			pass
	if model is None or tokenizer is None:
		tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
		model = AutoModelForSequenceClassification.from_pretrained(
			"distilbert-base-uncased", num_labels=2
		)
	return model, tokenizer


def model_forward(model: Any, inputs: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Any]:
	"""Run a forward pass. If model is None, compute a simple heuristic.
	Returns (logits, raw_attentions)
	"""
	if model is None or torch is None:
		# Heuristic: risk increases slightly with text length
		length = int(inputs.get("length", 0))
		logits = np.array([[0.5, min(5.0, 0.01 * length + 0.5)]], dtype=np.float32)
		return logits, None

	with torch.no_grad():
		device = torch.device("cpu")
		pt_inputs = {k: torch.tensor(v).to(device) for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
		outputs = model(**pt_inputs, output_attentions=True)
		logits = outputs.logits.detach().cpu().numpy()
		attn = outputs.attentions  # tuple of layers
		return logits, attn


class _SimpleTokenizer:
	"""Minimal tokenizer stub for fallback path."""
	def __init__(self):
		self.cls_token = "[CLS]"
		self.sep_token = "[SEP]"

	def tokenize(self, text: str):
		return text.strip().split()
