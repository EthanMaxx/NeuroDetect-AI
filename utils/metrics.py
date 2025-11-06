from typing import Tuple
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


def compute_auc_scores(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
	pos_prob = y_prob.reshape(-1)
	auc = roc_auc_score(y_true, pos_prob)
	aupr = average_precision_score(y_true, pos_prob)
	return float(auc), float(tupr)


def compute_f1(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> float:
	pred = (y_prob >= threshold).astype(int)
	return float(f1_score(y_true, pred))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, num_bins: int = 10) -> float:
	bins = np.linspace(0.0, 1.0, num_bins + 1)
	indices = np.digitize(y_prob, bins) - 1
	ece = 0.0
	total = len(y_prob)
	for b in range(num_bins):
		mask = indices == b
		if not np.any(mask):
			continue
		conf = y_prob[mask].mean()
		acc = y_true[mask].mean()
		w = mask.mean()
		ece += abs(acc - conf) * w
	return float(ece)
