from typing import Dict, Any, List, Tuple
import os
import numpy as np

from utils.preprocess_text import clean_text, tokenize_text
from models.text.distilbert_classifier import load_model as load_text_model, model_forward
from models.text.explain_text import compute_attention_heatmap, integrated_gradients

from utils.preprocess_mri import load_nifti, standardize, select_slices
from models.mri.monai_25d import load_model as load_mri_model, inference as mri_inference
from models.mri.explain_mri import GradCAM


def _softmax(x: np.ndarray) -> np.ndarray:
	x = x - np.max(x, axis=-1, keepdims=True)
	exp = np.exp(x)
	return exp / (np.sum(exp, axis=-1, keepdims=True) + 1e-8)


def predict_text(text: str, config: Dict[str, Any]) -> Dict[str, Any]:
	"""End-to-end text inference with lightweight fallbacks.

	Returns keys: risk_score, probs, tokens, attn, ig_scores
	"""
	clean = clean_text(text)
	tokens, inputs = tokenize_text(clean, config.get("max_length", 256))

	model, tokenizer = load_text_model(config.get("model_dir", "models_registry/text/NeuroDetectText-v1"))
	logits, raw_attn = model_forward(model, inputs)
	probs = _softmax(logits)
	risk_score = float(probs[0, 1]) if probs.ndim == 2 and probs.shape[1] >= 2 else float(probs[0, 0])

	# Explainability stubs
	attn_map = compute_attention_heatmap(raw_attn, len(tokens))  # shape [len(tokens)]
	ig = integrated_gradients(model, inputs, target_index=1, num_steps=16)

	return {
		"risk_score": risk_score,
		"probs": {"control": float(probs[0, 0]), "risk": float(probs[0, 1] if probs.shape[1] > 1 else 0.0)},
		"tokens": tokens,
		"attn": [attn_map.tolist()],
		"ig_scores": ig.tolist() if isinstance(ig, np.ndarray) else [],
	}


def predict_mri(nifti_path: str, config: Dict[str, Any]) -> Dict[str, Any]:
	"""MRI prediction using 2.5D stacks and Grad-CAM overlays.
	If nifti_path is empty or file missing, use a synthetic dummy volume.
	"""
	try:
		vol = load_nifti(nifti_path)
	except Exception:
		vol = load_nifti("synthetic")
	vol = standardize(vol)
	stacks = select_slices(vol, num_stacks=config.get("num_stacks", 3), stack_depth=3, axis=2)  # (N, 3, H, W)
	# resize/crop to 224
	H, W = stacks.shape[-2], stacks.shape[-1]
	if (H, W) != (224, 224):
		pad_h = max(0, 224 - H)
		pad_w = max(0, 224 - W)
		stacks = np.pad(stacks, ((0,0),(0,0),(pad_h//2, pad_h - pad_h//2),(pad_w//2, pad_w - pad_w//2)), mode='constant')
		stacks = stacks[:, :, :224, :224]

	model = load_mri_model(config.get("model_dir", "models_registry/mri/NeuroDetectMRI-v1"))
	logits = mri_inference(model, stacks.astype(np.float32))
	probs = _softmax(logits)
	mean_prob = probs.mean(axis=0)
	risk_score = float(mean_prob[1] if mean_prob.size > 1 else mean_prob[0])

	# Grad-CAM
	cam_maps = None
	try:
		cam = GradCAM(model)
		cam_maps = cam(stacks.astype(np.float32), target_index=1)
	except Exception:
		cam_maps = np.zeros((stacks.shape[0], 224, 224), dtype=np.float32)

	return {
		"risk_score": risk_score,
		"probs": {"control": float(mean_prob[0]), "risk": float(mean_prob[1] if mean_prob.size > 1 else 0.0)},
		"slices": stacks.astype(np.float32),
		"gradcam": cam_maps.astype(np.float32),
		"gradcam_slices": cam_maps.astype(np.float32),
	}
