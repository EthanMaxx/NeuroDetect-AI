import streamlit as st


def text_uploader() -> str:
	st.subheader("Upload Transcript")
	text_input = st.text_area("Paste transcript", height=200)
	uploaded = st.file_uploader("...or upload .txt", type=["txt"]) 
	if uploaded is not None:
		text_input = uploaded.read().decode("utf-8", errors="ignore")
	return text_input or ""
