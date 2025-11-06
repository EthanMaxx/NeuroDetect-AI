from app.services.inference_service import predict_text
from pipelines.text_pipeline import train_and_evaluate


def test_inference_contract():
	res = predict_text("hello there this is a short transcript", {"max_length": 32})
	assert "risk_score" in res and isinstance(res["risk_score"], float)
	assert "probs" in res and "risk" in res["probs"]
	assert "tokens" in res
	assert "attn" in res
	assert "ig_scores" in res


def test_pipeline_eval_runs():
	metrics = train_and_evaluate("data/samples/sample_texts.csv", {"max_length": 32})
	for k in ["auc", "aupr", "f1", "ece", "num_val"]:
		assert k in metrics
