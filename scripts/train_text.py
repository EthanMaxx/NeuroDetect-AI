import os
import json
import argparse
import random
from typing import Dict, Any

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score

from datasets.text_datasets import load_text_dataset
from utils.preprocess_text import clean_text


def parse_args():
	p = argparse.ArgumentParser(description="Train DistilBERT text classifier")
	p.add_argument("--data_path", type=str, default="data/samples/sample_texts.csv")
	p.add_argument("--output_dir", type=str, default="models_registry/text/NeuroDetectText-v1")
	p.add_argument("--max_length", type=int, default=256)
	p.add_argument("--epochs", type=int, default=1)
	p.add_argument("--batch_size", type=int, default=8)
	p.add_argument("--lr", type=float, default=5e-5)
	p.add_argument("--seed", type=int, default=42)
	return p.parse_args()


def set_seed(seed: int):
	random.seed(seed)
	np.random.seed(seed)
	try:
		import torch
		torch.manual_seed(seed)
		except Exception:
		pass


def get_trainer(texts, labels, max_length: int, lr: float, batch_size: int, epochs: int, output_dir: str):
	from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
	import numpy as np

	tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

	def preprocess(examples):
		return tokenizer(
			examples["text"],
			max_length=max_length,
			padding=True,
			truncation=True,
		)

	# Build HuggingFace Dataset from lists to avoid extra deps
	from datasets import Dataset as HFDataset  # lightweight
	cleaned = [clean_text(t) for t in texts]
	ds = HFDataset.from_dict({"text": cleaned, "label": labels})
	# split
	idx = np.arange(len(cleaned))
	np.random.shuffle(idx)
	split = int(0.9 * len(idx))
	train_idx, val_idx = idx[:split], idx[split:]
	ds_train = ds.select(train_idx).map(preprocess, batched=True)
	ds_val = ds.select(val_idx).map(preprocess, batched=True)
	ds_train.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
	ds_val.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

	model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

	def compute_metrics(eval_pred):
		logits, labels_arr = eval_pred
		probs = softmax_np(logits)
		preds = (probs[:, 1] >= 0.5).astype(int)
		metrics = {
			"accuracy": float(accuracy_score(labels_arr, preds)),
			"f1": float(f1_score(labels_arr, preds)),
			"auroc": float(roc_auc_score(labels_arr, probs[:, 1])) if len(np.unique(labels_arr)) > 1 else 0.0,
			"auprc": float(average_precision_score(labels_arr, probs[:, 1])) if len(np.unique(labels_arr)) > 1 else 0.0,
		}
		return metrics

	args = TrainingArguments(
		output_dir=output_dir,
		learning_rate=lr,
		per_device_train_batch_size=batch_size,
		per_device_eval_batch_size=batch_size,
		num_train_epochs=epochs,
		evaluation_strategy="epoch",
		save_strategy="epoch",
		load_best_model_at_end=True,
		metric_for_best_model="f1",
		report_to=[],
	)

	trainer = Trainer(
		model=model,
		args=args,
		train_dataset=ds_train,
		eval_dataset=ds_val,
		compute_metrics=compute_metrics,
	)
	return trainer, tokenizer


def softmax_np(x):
	x = x - np.max(x, axis=-1, keepdims=True)
	exp = np.exp(x)
	return exp / (np.sum(exp, axis=-1, keepdims=True) + 1e-8)


def main():
	args = parse_args()
	set_seed(args.seed)
	os.makedirs(args.output_dir, exist_ok=True)

	texts, labels = load_text_dataset(args.data_path)
	trainer, tokenizer = get_trainer(texts, labels, args.max_length, args.lr, args.batch_size, args.epochs, args.output_dir)

	print("Starting training...")
	trainer.train()
	print("Evaluating...")
	metrics = trainer.evaluate()
	print("Validation metrics:", metrics)

	print("Saving model and tokenizer to", args.output_dir)
	trainer.save_model(args.output_dir)
	tokenizer.save_pretrained(args.output_dir)

	with open(os.path.join(args.output_dir, "results.json"), "w", encoding="utf-8") as f:
		json.dump({"metrics": metrics}, f, indent=2)


if __name__ == "__main__":
	main()
