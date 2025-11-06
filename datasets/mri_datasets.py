from typing import List, Tuple
import os


def find_nifti_files(root: str) -> List[str]:
	paths: List[str] = []
	for dirpath, _, filenames in os.walk(root):
		for fn in filenames:
			l = fn.lower()
			if l.endswith(".nii") or l.endswith(".nii.gz"):
				paths.append(os.path.join(dirpath, fn))
	return sorted(paths)


def load_mri_dataset(root: str) -> Tuple[List[str], List[int]]:
	"""Return (nifti_paths, labels). If labels.csv found at root, read filename,label; else zeros.
	If no files found, fallback to empty list (tests may use synthetic arrays directly).
	"""
	paths = find_nifti_files(root)
	labels = [0] * len(paths)
	labels_file = os.path.join(root, "labels.csv")
	if os.path.exists(labels_file):
		import csv
		label_map = {}
		with open(labels_file, "r", encoding="utf-8") as f:
			reader = csv.DictReader(f)
			for row in reader:
				label_map[row["filename"]] = int(row.get("label", 0))
		labels = [label_map.get(os.path.basename(p), 0) for p in paths]
	return paths, labels
