import numpy as np

from pipelines.mri_pipeline import evaluate
from models.mri.explain_mri import GradCAM
from models.mri.monai_25d import load_model
from app.services.inference_service import predict_mri


def test_mri_pipeline_eval_runs():
	metrics = evaluate("data/nonexistent", {"num_stacks": 3})
	for k in ["auc", "aupr", "f1", "ece", "num_val"]:
		assert k in metrics


def test_gradcam_shapes():
	model = load_model("models_registry/mri/NeuroDetectMRI-v1")
	cam = GradCAM(model)
	x = np.random.randn(2, 3, 224, 224).astype(np.float32)
	heat = cam(x, target_index=1)
	assert heat.shape == (2, 224, 224)


def test_predict_mri_synthetic_shapes():
	res = predict_mri("synthetic", {"num_stacks": 3})
	assert "risk_score" in res and "probs" in res and "slices" in res and "gradcam" in res
	slices = res["slices"]
	heat = res.get("gradcam_slices") or res["gradcam"]
	assert slices.shape[0] == 3 and slices.shape[1] == 3
	assert heat.shape[0] == 3 and heat.shape[1] == 224 and heat.shape[2] == 224
