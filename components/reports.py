from typing import Dict, Any, List
import json
import datetime as dt


def summarize_vitals(history: List[Dict[str, float]]) -> Dict[str, float]:
	if not history:
		return {"hr_mean": 0.0, "temp_mean": 0.0, "rt_ms_mean": 0.0, "hr_std": 0.0, "temp_std": 0.0, "rt_ms_std": 0.0, "context_score": 0.0}
	hr = [float(v.get("hr", 0.0)) for v in history]
	temp = [float(v.get("temp", 0.0)) for v in history]
	rt = [float(v.get("rt_ms", 0.0)) for v in history]
	import numpy as np
	hr_mean, temp_mean, rt_mean = (float(np.mean(hr)) if hr else 0.0, float(np.mean(temp)) if temp else 0.0, float(np.mean(rt)) if rt else 0.0)
	hr_std, temp_std, rt_std = (float(np.std(hr)) if hr else 0.0, float(np.std(temp)) if temp else 0.0, float(np.std(rt)) if rt else 0.0)
	# Context score: normalize std ranges and average (bounded to [0,1])
	score_components = []
	if hr:
		score_components.append(min(1.0, hr_std / 15.0))
	if temp:
		score_components.append(min(1.0, temp_std / 0.5))
	if rt:
		score_components.append(min(1.0, rt_std / 150.0))
	context_score = float(np.mean(score_components)) if score_components else 0.0
	return {
		"hr_mean": hr_mean, "temp_mean": temp_mean, "rt_ms_mean": rt_mean,
		"hr_std": hr_std, "temp_std": temp_std, "rt_ms_std": rt_std,
		"context_score": context_score,
	}


def build_html_report(prediction: Dict[str, Any], vitals_history: List[Dict[str, float]]) -> bytes:
	summary = summarize_vitals(vitals_history)
	now = dt.datetime.utcnow().isoformat() + "Z"
	html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset=\"utf-8\" />
<title>NeuroDetect-AI Report</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; }}
.section {{ margin-bottom: 16px; }}
.table {{ border-collapse: collapse; }}
.table td, .table th {{ border: 1px solid #ddd; padding: 8px; }}
.table th {{ background: #f2f2f2; }}
</style>
</head>
<body>
<h2>NeuroDetect-AI — Inference Report</h2>
<p><i>Generated: {now}</i></p>
<div class=\"section\">
<h3>Prediction</h3>
<table class=\"table\">
<tr><th>Risk Score</th><td>{prediction.get('risk_score', 0.0):.3f}</td></tr>
<tr><th>Probabilities</th><td><pre>{json.dumps(prediction.get('probs', {}), indent=2)}</pre></td></tr>
</table>
</div>
<div class=\"section\">
<h3>Vitals Summary</h3>
<table class=\"table\">
<tr><th>HR mean</th><td>{summary['hr_mean']:.1f} bpm</td></tr>
<tr><th>HR std</th><td>{summary['hr_std']:.1f}</td></tr>
<tr><th>Temp mean</th><td>{summary['temp_mean']:.1f} °C</td></tr>
<tr><th>Temp std</th><td>{summary['temp_std']:.2f}</td></tr>
<tr><th>Reaction Time mean</th><td>{summary['rt_ms_mean']:.0f} ms</td></tr>
<tr><th>Reaction Time std</th><td>{summary['rt_ms_std']:.0f} ms</td></tr>
<tr><th>Context Score</th><td>{summary['context_score']:.2f}</td></tr>
</table>
</div>
</body>
</html>
"""
	return html.encode("utf-8")


def build_json_report(prediction: Dict[str, Any], vitals_history: List[Dict[str, float]], modality: str = "text") -> bytes:
	summary = summarize_vitals(vitals_history)
	payload = {
		"modality": modality,
		"prediction": prediction,
		"vitals_summary": summary,
		"num_vitals": len(vitals_history),
	}
	return json.dumps(payload, indent=2).encode("utf-8")


def build_pdf_report(prediction: Dict[str, Any], vitals_history: List[Dict[str, float]]) -> bytes:
	try:
		from reportlab.lib.pagesizes import letter
		from reportlab.pdfgen import canvas
		from io import BytesIO
		buf = BytesIO()
		c = canvas.Canvas(buf, pagesize=letter)
		w, h = letter
		c.setFont("Helvetica", 12)
		c.drawString(72, h-72, "NeuroDetect-AI — Inference Report")
		summary = summarize_vitals(vitals_history)
		c.drawString(72, h-96, f"Risk Score: {prediction.get('risk_score', 0.0):.3f}")
		c.drawString(72, h-114, f"Context Score: {summary['context_score']:.2f}")
		c.drawString(72, h-132, f"HR mean/std: {summary['hr_mean']:.1f}/{summary['hr_std']:.1f}")
		c.drawString(72, h-150, f"Temp mean/std: {summary['temp_mean']:.1f}/{summary['temp_std']:.2f}")
		c.drawString(72, h-168, f"RT mean/std: {summary['rt_ms_mean']:.0f}/{summary['rt_ms_std']:.0f}")
		c.showPage()
		c.save()
		buf.seek(0)
		return buf.getvalue()
	except Exception:
		return b""
