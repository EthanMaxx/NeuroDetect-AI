from typing import List, Tuple
import os
import numpy as np

try:
	import nibabel as nib
except Exception:
	nib = None


def load_nifti(path: str) -> np.ndarray:
	"""Load a NIfTI volume (or .npy) and return float32 numpy array.
	If nibabel unavailable or file missing, return a synthetic dummy volume.
	"""
	# Synthetic trigger
	if path is None or path == "" or str(path).lower() in {"synthetic", "dummy"}:
		return _synthetic_volume()
	# NPY support
	if str(path).lower().endswith(".npy") and os.path.exists(path):
		try:
			arr = np.load(path)
			arr = np.asarray(arr, dtype=np.float32)
			if arr.ndim == 4:
				arr = arr[..., 0]
			return arr
		except Exception:
			return _synthetic_volume()
	# NIfTI via nibabel
	if nib is None or not os.path.exists(path):
		return _synthetic_volume()
	img = nib.load(path)
	vol = img.get_fdata(dtype=np.float32)
	if vol.ndim == 4:
		vol = vol[..., 0]
	return np.asarray(vol, dtype=np.float32)


def _synthetic_volume(shape: Tuple[int, int, int] = (160, 192, 160)) -> np.ndarray:
	z, y, x = shape
	# Create a smooth gradient with a central Gaussian blob
	zz, yy, xx = np.meshgrid(
		np.linspace(-1, 1, z), np.linspace(-1, 1, y), np.linspace(-1, 1, x), indexing="ij"
	)
	blob = np.exp(-((zz**2 + yy**2 + xx**2) / 0.5))
	noise = 0.05 * np.random.randn(z, y, x).astype(np.float32)
	vol = blob.astype(np.float32) + noise
	return vol


def standardize(volume: np.ndarray) -> np.ndarray:
	v = volume.astype(np.float32)
	m = np.mean(v)
	s = np.std(v) + 1e-8
	return (v - m) / s


def select_slices(volume: np.ndarray, num_stacks: int = 3, stack_depth: int = 3, axis: int = 2) -> np.ndarray:
	"""Select evenly spaced slice stacks along the given axis.
	Returns array of shape (num_stacks, stack_depth, H, W) where stack_depth consecutive slices form a stack.
	"""
	vol = volume
	if axis == 0:
		D, H, W = vol.shape[0], vol.shape[1], vol.shape[2]
		getter = lambda idx: vol[idx, :, :]
	elif axis == 1:
		H, D, W = vol.shape[1], vol.shape[0], vol.shape[2]
		getter = lambda idx: vol[:, idx, :]
	else:
		H, W, D = vol.shape[0], vol.shape[1], vol.shape[2]
		getter = lambda idx: vol[:, :, idx]

	indices = np.linspace(stack_depth // 2, D - stack_depth // 2 - 1, num=num_stacks)
	indices = np.clip(indices.astype(int), stack_depth // 2, D - stack_depth // 2 - 1)
	stacks = []
	for center in indices:
		slices = []
		for offset in range(-(stack_depth // 2), (stack_depth // 2) + 1):
			idx = int(center + offset)
			sl = getter(idx)
			slices.append(sl)
		stack = np.stack(slices, axis=0).astype(np.float32)
		stacks.append(stack)
	return np.stack(stacks, axis=0)
