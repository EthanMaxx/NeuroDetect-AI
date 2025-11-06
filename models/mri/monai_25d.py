from typing import Any, Tuple
import os
import numpy as np

try:
	import torch
	import torch.nn as nn
	except_import_error = None
except Exception as e:
	except_import_error = e
	torch = None
	nn = None


class Simple2p5DCNN(nn.Module):
	def __init__(self, num_classes: int = 2):
		super().__init__()
		self.features = nn.Sequential(
			nn.Conv2d(3, 16, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.MaxPool2d(2),
			nn.Conv2d(16, 32, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.MaxPool2d(2),
			nn.Conv2d(32, 64, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.AdaptiveAvgPool2d((1, 1)),
		)
		self.classifier = nn.Linear(64, num_classes)

	def forward(self, x):
		x = self.features(x)
		x = x.view(x.size(0), -1)
		return self.classifier(x)


def load_model(model_dir: str) -> Any:
	"""Load weights if available, else initialize a fresh model."""
	if torch is None:
		return None
	model = Simple2p5DCNN(num_classes=2)
	weights = os.path.join(model_dir, "weights.pt")
	if os.path.exists(weights):
		state = torch.load(weights, map_location="cpu")
		model.load_state_dict(state)
	model.eval()
	return model


def inference(model: Any, stacks: np.ndarray) -> np.ndarray:
	"""Run inference on N stacks. stacks shape: (N, C=3, H, W). Returns logits (N, 2)."""
	if model is None or torch is None:
		# heuristic: center intensity relates to risk
		s = stacks.mean(axis=(2, 3))
		logits = np.stack([0.5 * np.ones(s.shape[0]), s.mean(axis=1)], axis=1)
		return logits.astype(np.float32)
	with torch.no_grad():
		x = torch.tensor(stacks, dtype=torch.float32)
		logits = model(x).detach().cpu().numpy()
		return logits
