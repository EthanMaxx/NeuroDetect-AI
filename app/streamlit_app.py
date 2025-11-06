import os
import io
import json
import time
from typing import Dict, Any

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from services.inference_service import predict_text, predict_mri
from services.serial_service import get_mock_vitals_stream, iter_serial, read_serial_data
from utils.io import load_yaml_config
from components.uploader import text_uploader
from components.explanations import show_attention_tokens, show_ig_bar
from components.reports import build_html_report, build_json_report, summarize_vitals, build_pdf_report


st.set_page_config(page_title="NeuroDetect-AI", layout="wide")


def render_header():
	st.title("NeuroDetect-AI")
	st.caption("Research prototype — not for clinical use")


def render_modality_selector() -> str:
	return st.sidebar.selectbox("Select Modality", ["Text", "MRI"])


def _init_vitals_state():
	if "vitals_history" not in st.session_state:
		st.session_state["vitals_history"] = []
	if "vitals_running" not in st.session_state:
		st.session_state["vitals_running"] = False
	if "vitals_source" not in st.session_state:
		st.session_state["vitals_source"] = "Mock"


def render_vitals_panel():
	st.sidebar.subheader("Live Vitals (Wokwi Simulation)")
	source = st.sidebar.selectbox("Source", ["Mock", "Serial", "WebSocket"], index=0)
	st.session_state["vitals_source"] = source
	placeholder = st.sidebar.empty()
	chart_hr = st.sidebar.line_chart()
	chart_temp = st.sidebar.line_chart()
	chart_rt = st.sidebar.line_chart()

	def update_charts(v):
		st.session_state["vitals_history"].append(v)
		chart_hr.add_rows({"HR": [v["hr"]]})
		chart_temp.add_rows({"Temp": [v["temp"]]})
		chart_rt.add_rows({"RT(ms)": [v["rt_ms"]]})

	col_a, col_b = st.sidebar.columns(2)
	if col_a.button("Start Simulation", type="primary"):
		st.session_state["vitals_running"] = True
	if col_b.button("Stop Simulation"):
		st.session_state["vitals_running"] = False

	port = os.getenv("SERIAL_PORT", "COM3")
	baud = int(os.getenv("SERIAL_BAUD", "115200"))
	if source == "Serial":
		port = st.sidebar.text_input("Serial Port", value=port)
		baud = st.sidebar.number_input("Baud", value=baud)
	elif source == "WebSocket":
		ws_url = st.sidebar.text_input("WS URL", value="ws://localhost:8765")

	# Pull new vitals when running
	if st.session_state["vitals_running"]:
		# Run a short bounded loop per render to avoid blocking
		max_items = 5
		if source == "Mock":
			for i, v in enumerate(get_mock_vitals_stream(max_items=max_items, delay_sec=0.2)):
				placeholder.json(v)
				update_charts(v)
		elif source == "Serial":
			for i, v in enumerate(iter_serial(port, baud=baud, max_items=max_items)):
				placeholder.json(v)
				update_charts(v)
		else:
			# WebSocket: call async generator in a minimal loop
			try:
				import asyncio
				async def read_ws_once():
					count = 0
					async for v in read_serial_data(ws_url, max_items=max_items):
						placeholder.json(v)
						update_charts(v)
						count += 1
						if count >= max_items:
							break
				asyncio.run(read_ws_once())
			except Exception:
				pass

	# Context score metric
	summary = summarize_vitals(st.session_state.get("vitals_history", []))
	st.sidebar.metric("Context Score", f"{summary['context_score']:.2f}")


def render_text_mvp(config: Dict[str, Any]):
	st.subheader("Text Modality (MVP)")
	upload_tab, predict_tab, report_tab = st.tabs(["Upload", "Predict & Explain", "Report"])

	with upload_tab:
		text_input = text_uploader()
		st.session_state["text_input"] = text_input

	with predict_tab:
		st.info("The model produces a risk score and token-level explanations.")
		if st.button("Run Inference", type="primary"):
			text_input = st.session_state.get("text_input", "")
			if not text_input.strip():
				st.warning("Please provide transcript text.")
			else:
				with st.spinner("Running inference..."):
					result = predict_text(text_input, config=config)
					st.session_state["last_prediction"] = result
					risk = result.get("risk_score", 0.0)
					probs = result.get("probs", {})
					attn = result.get("attn", [])
					tokens = result.get("tokens", [])
					ig_scores = result.get("ig_scores", [])
					st.metric("Risk Score", f"{risk:.3f}")
					st.write("Class Probabilities:", probs)
					if tokens and attn:
						st.markdown("**Attention**")
						show_attention_tokens(tokens, attn[0] if len(attn) > 0 else [])
					if ig_scores:
						st.markdown("**Integrated Gradients**")
						show_ig_bar(ig_scores)

	with report_tab:
		st.caption("Export a structured report including vitals summary.")
		pred = st.session_state.get("last_prediction", {})
		vitals_hist = st.session_state.get("vitals_history", [])
		if st.button("Build HTML Report"):
			report_bytes = build_html_report(pred, vitals_hist)
			st.download_button("Download HTML Report", data=report_bytes, file_name="neurodetect_report.html", mime="text/html")
		if st.button("Build JSON Report"):
			json_bytes = build_json_report(pred, vitals_hist, modality="text")
			st.download_button("Download JSON Report", data=json_bytes, file_name="neurodetect_report.json", mime="application/json")
		if st.button("Build PDF Report"):
			pdf_bytes = build_pdf_report(pred, vitals_hist)
			if pdf_bytes:
				st.download_button("Download PDF Report", data=pdf_bytes, file_name="neurodetect_report.pdf", mime="application/pdf")
			else:
				st.warning("PDF generation unavailable (missing reportlab) — install and retry.")


def _save_uploaded_to_temp(uploaded) -> str:
	import tempfile
	fd, tmp = tempfile.mkstemp(suffix="_upload")
	with os.fdopen(fd, "wb") as f:
		f.write(uploaded.read())
	return tmp


def _render_mri_overlays(slices: np.ndarray, gradcam: np.ndarray, max_show: int = 3) -> bytes:
	n = min(max_show, slices.shape[0])
	fig, axes = plt.subplots(1, n, figsize=(4*n, 4))
	if n == 1:
		axes = [axes]
	for i in range(n):
		ax = axes[i]
		sl = slices[i]
		img = sl.mean(axis=0)
		heat = gradcam[i]
		ax.imshow(img, cmap="gray")
		ax.imshow(heat, cmap="jet", alpha=0.35)
		ax.set_axis_off()
		ax.set_title(f"Stack {i}")
	buf = io.BytesIO()
	plt.tight_layout()
	fig.savefig(buf, format="png", dpi=150)
	plt.close(fig)
	buf.seek(0)
	return buf.getvalue()


def render_mri(config: Dict[str, Any]):
	st.subheader("MRI Modality (2.5D + Grad-CAM)")
	uploaded = st.file_uploader("Upload NIfTI (.nii/.nii.gz) or ZIP of DICOMs", type=["nii", "nii.gz", "zip"])
	if st.button("Run MRI Inference", type="primary"):
		path = "synthetic"
		if uploaded is not None:
			name = (uploaded.name or "").lower()
			if name.endswith((".nii", ".nii.gz")):
				path = _save_uploaded_to_temp(uploaded)
			elif name.endswith(".zip"):
				st.info("DICOM ZIP not parsed yet — using synthetic volume fallback.")
				path = "synthetic"
		with st.spinner("Running MRI inference..."):
			result = predict_mri(path, config)
			st.session_state["last_mri_prediction"] = result
			risk = result.get("risk_score", 0.0)
			probs = result.get("probs", {})
			slices = result.get("slices")
			gradcam = result.get("gradcam_slices") or result.get("gradcam")
			st.metric("MRI Risk Score", f"{risk:.3f}")
			st.write("Class Probabilities:", probs)
			if slices is not None and gradcam is not None:
				png_bytes = _render_mri_overlays(slices, gradcam, max_show=3)
				st.image(png_bytes)
				st.download_button("Download Grad-CAM PNG", data=png_bytes, file_name="mri_gradcam.png", mime="image/png")
				report_json = build_json_report({"risk_score": risk, "probs": probs}, st.session_state.get("vitals_history", []), modality="mri")
				st.download_button("Download JSON Report", data=report_json, file_name="mri_result.json", mime="application/json")


def main():
	_init_vitals_state()
	render_header()
	modality = render_modality_selector()

	text_config_path = os.path.join("configs", "text_config.yaml")
	text_config = load_yaml_config(text_config_path) if os.path.exists(text_config_path) else {}
	mri_config_path = os.path.join("configs", "mri_config.yaml")
	mri_config = load_yaml_config(mri_config_path) if os.path.exists(mri_config_path) else {"num_stacks": 3}

	render_vitals_panel()

	if modality == "Text":
		render_text_mvp(text_config)
	else:
		render_mri(mri_config)


if __name__ == "__main__":
	main()
