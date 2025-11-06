from typing import Dict, Any, List, Tuple
import numpy as np

from datasets.text_datasets import load_text_dataset
from utils.preprocess_text import clean_text, tokenize_text
from utils.metrics import compute_auc_scores, compute_f1, expected_calibration_error
from models.text.distilbert_classifier import load_model, model_forward


def train_and_evaluate(data_path: str, config: Dict[str, Any]) -> Dict[str, Any]:
	texts, labels = load_text_dataset(data_path)
	labels_np = np.array(labels, dtype=np.int32)

	# Simple split
	idx = np.arange(len(texts))
	np.random.seed(42)
	np.random.shuffle(idx)
	split = int(0.8 * len(idx))
	train_idx, val_idx = idx[:split], idx[split:]

	model, tokenizer = load_model(config.get("model_dir", "models_registry/text/NeuroDetectText-v1"))

	# Fallback "training": no updates, just evaluate model as-is
	probs_val: List[float] = []
	for i in val_idx:
		clean = clean_text(texts[i])
		_, inputs = tokenize_text(clean, config.get("max_length", 256))
		logits, _ = model_forward(model, inputs)
		exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
		p = exp / (exp.sum(axis=-1, keepdims=True) + 1e-8)
		probs_val.append(float(p[0, 1] if p.shape[1] > 1 else p[0, 0]))
	probs_val_np = np.array(probs_val, dtype=np.float32)
	y_true = labels_np[val_idx]

	auc, aupr = compute_auc_scores(y_true, probs_val_np)
	f1 = compute_f1(y_true, probs_val_np)
	ece = expected_calibration_error(y_true, probs_val_np)

	return {"auc": auc, "aupr": aupr, "f1": f1, "ece": ece, "num_val": len(val_idx)}
