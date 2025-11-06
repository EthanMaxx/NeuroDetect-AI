from app.services.inference_service import predict_text


def test_predict_text_keys():
	config = {"max_length": 32}
	result = predict_text("hello world", config)
	for key in ["risk_score", "probs", "tokens", "attn", "ig_scores"]:
		assert key in result
