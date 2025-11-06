from typing import List, Tuple, Optional
import os
import csv


def load_text_dataset(path: str) -> Tuple[List[str], List[int]]:
	"""Load dataset of transcripts and binary labels.
	Supports:
	- CSV at path: file with columns text,label
	- Directory with CSVs or txt files and a labels.csv with filename,label
	- Fallback to a tiny synthetic dataset if not found
	"""
	texts: List[str] = []
	labels: List[int] = []
	if os.path.isfile(path) and path.lower().endswith(".csv"):
		with open(path, "r", encoding="utf-8") as f:
			reader = csv.DictReader(f)
			for row in reader:
				texts.append(row.get("text", ""))
				labels.append(int(row.get("label", 0)))
		return texts, labels
	if os.path.isdir(path):
		label_map = {}
		labels_file = os.path.join(path, "labels.csv")
		if os.path.exists(labels_file):
			with open(labels_file, "r", encoding="utf-8") as f:
				reader = csv.DictReader(f)
				for row in reader:
					label_map[row["filename"]] = int(row["label"]) if "label" in row else 0
			for fname in os.listdir(path):
				if fname.lower().endswith(".txt"):
					with open(os.path.join(path, fname), "r", encoding="utf-8", errors="ignore") as t:
						texts.append(t.read())
						labels.append(int(label_map.get(fname, 0)))
			return texts, labels
	# synthetic fallback
	texts = [
		"today i went to the store and forgot my list but i managed to buy everything",
		"uh well i i can't remember what i was going to say but it was important",
	]
	labels = [0, 1]
	return texts, labels
