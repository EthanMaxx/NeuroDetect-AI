from typing import List
import numpy as np
import streamlit as st


def show_attention_tokens(tokens: List[str], attn_scores: List[float]):
	if not tokens or not attn_scores:
		st.info("No attention scores available.")
		return
	scores = np.array(attn_scores, dtype=np.float32)
	scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
	colored = []
	for tok, w in zip(tokens, scores):
		alpha = max(0.15, float(w))
		colored.append(f"<span style='background-color: rgba(255,0,0,{alpha}); padding:2px'>{tok}</span>")
	st.markdown(" ".join(colored), unsafe_allow_html=True)


def show_ig_bar(ig_scores: List[float]):
	if not ig_scores:
		st.info("No IG scores available.")
		return
	st.bar_chart(np.array(ig_scores, dtype=np.float32))
