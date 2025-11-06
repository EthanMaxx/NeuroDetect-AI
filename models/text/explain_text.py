from typing import Any, List
import numpy as np

try:
	import torch
	from captum.attr import IntegratedGradients
	except_import_error = None
except Exception as e:
	except_import_error = e
	torch = None
	IntegratedGradients = None


def compute_attention_heatmap(raw_attentions: Any, num_tokens: int) -> np.ndarray:
	"""Produce a 1D importance vector over tokens.
	If transformer attentions are present, approximate by averaging last layer heads.
	Else return a gentle ramp as a placeholder.
	"""
	if raw_attentions is None or num_tokens <= 0:
		return np.zeros((max(1, num_tokens),), dtype=np.float32)
	try:
		# raw_attentions: tuple(L) each [B, H, T, T]; take last layer, mean heads, mean over source tokens
		last = raw_attentions[-1]
		att = last[0]  # [H, T, T]
		att = att.mean(axis=0)  # [T, T]
		imp = att.mean(axis=0)  # [T]
		return imp[:num_tokens].astype(np.float32)
	except Exception:
		# Fallback: ramp
		return np.linspace(0.2, 1.0, num=num_tokens, dtype=np.float32)


def integrated_gradients(model: Any, inputs: dict, target_index: int = 1, num_steps: int = 32) -> np.ndarray:
	"""Placeholder IG returning zeros with token length size if input_ids present, else empty array."""
	ids = inputs.get("input_ids")
	mask = inputs.get("attention_mask")
	if ids is None:
		return np.array([], dtype=np.float32)
	seq_len = ids.shape[1] if hasattr(ids, "shape") else 0
	if model is None or torch is None or IntegratedGradients is None:
		return np.zeros((seq_len,), dtype=np.float32)

	model.eval()
	device = torch.device("cpu")
	pt_ids = torch.tensor(ids).to(device)
	pt_mask = torch.tensor(mask).to(device) if mask is not None else None

	def forward_emb(inputs_emb):
		# Re-embed path-free IG via embedding replacement if model supports inputs_embeds
		outputs = model(inputs_embeds=inputs_emb, attention_mask=pt_mask)
		logits = outputs.logits
		return logits[:, target_index]

	# Obtain embeddings baseline as zeros
	with torch.no_grad():
		emb_layer = model.get_input_embeddings()
		emb = emb_layer(pt_ids)
		baseline = torch.zeros_like(emb)

	ig = IntegratedGradients(forward_emb)
	attr, _ = ig.attribute(inputs=emb, baselines=baseline, return_convergence_delta=True, n_steps=num_steps)
	# Aggregate token attributions across hidden dim
	attr_sum = attr.norm(p=1, dim=-1).detach().cpu().numpy()[0]
	return attr_sum
