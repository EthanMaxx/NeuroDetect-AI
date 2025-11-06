from typing import Any, Tuple
import numpy as np

try:
	import torch
	except_import_error = None
except Exception as e:
	except_import_error = e
	torch = None


class GradCAM:
	def __init__(self, model: Any, target_module_name: str = "features.6"):
		self.model = model
		self.target_activations = None
		self.gradients = None
		self.hook_handles = []
		if torch is not None and model is not None:
			target_module = dict(model.named_modules()).get(target_module_name)
			if target_module is not None:
				self.hook_handles.append(target_module.register_forward_hook(self._forward_hook))
				self.hook_handles.append(target_module.register_full_backward_hook(self._backward_hook))

	def _forward_hook(self, module, inp, out):
		self.target_activations = out.detach()

	def _backward_hook(self, module, grad_input, grad_output):
		self.gradients = grad_output[0].detach()

	def remove_hooks(self):
		for h in self.hook_handles:
			h.remove()
		self.hook_handles = []

	def __call__(self, x: np.ndarray, target_index: int = 1) -> np.ndarray:
		if self.model is None or torch is None:
			# Fallback: uniform heatmap
			N, C, H, W = x.shape
			return np.ones((N, H, W), dtype=np.float32)
		x_t = torch.tensor(x, dtype=torch.float32, requires_grad=True)
		self.model.zero_grad()
		logits = self.model(x_t)
		targets = logits[:, target_index].sum()
		targets.backward()
		A = self.target_activations  # (N, C, H, W)
		G = self.gradients  # (N, C, H, W)
		weights = G.mean(dim=(2, 3), keepdim=True)
		cam = (weights * A).sum(dim=1)  # (N, H, W)
		cam = torch.relu(cam)
		# Normalize each map
		cam_np = cam.detach().cpu().numpy()
		cam_norm = []
		for m in cam_np:
			mn, mx = m.min(), m.max()
			if mx - mn < 1e-8:
				cam_norm.append(np.zeros_like(m, dtype=np.float32))
			else:
				cam_norm.append(((m - mn) / (mx - mn)).astype(np.float32))
		return np.stack(cam_norm, axis=0)
