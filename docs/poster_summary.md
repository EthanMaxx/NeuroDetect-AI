# NeuroDetect-AI — Poster Summary

## Introduction
- Problem: Late diagnosis of neurodegenerative disorders and limited interpretability of ML tools.
- Aim: Research-only, transparent screening prototype combining language, MRI, and contextual vitals.
- Contribution: Modular pipelines, explainable inference, deployable Streamlit UI, and reproducible demos.

## Methods
### Architecture
- UI: Streamlit app with modality selector (Text, MRI), live vitals, explanations, and reports.
- Services: Inference orchestration for preprocessing → model → postprocessing.
- Models:
  - Text: DistilBERT classifier; attention + Integrated Gradients.
  - MRI: 2.5D CNN slice stacks (3-slice axial); Grad-CAM overlays.
- Vitals: Wokwi/Arduino simulator streaming HR, temperature, reaction time; context score from variability.

### Datasets
- Text: ADReSS (2020/2021) or DementiaBank (access-controlled). Synthetic sample for demo.
- MRI: OASIS/IXI. Synthetic dummy volume for demo and CI.

## Results (Qualitative)
- Text: Token heatmaps highlight semantically relevant words/phrases.
- MRI: Grad-CAM overlays on representative axial stacks show stable, localized saliency.
- Vitals: Live charts maintain stable 1-minute streams; context score summarizes variability.

[Placeholder: Token heatmap figure]

[Placeholder: MRI Grad-CAM overlays]

## Discussion
- Strengths: Transparent outputs, CPU-friendly demos, modular training/inference, simple deployment.
- Limitations: Research-only; dataset access constraints; calibration/uncertainty not finalized.
- Ethics: No PHI; subject-wise splits; disclaimers and calibration guidance; no clinical use.

## Deployment Notes
- Hugging Face Space (Streamlit), Dockerfile for reproducibility.
- CPU default; optional GPU to speed MRI Grad-CAM.

## Demo QR (Placeholder)
- Demo: Hugging Face Space URL
- QR Code Placeholder
