# Changelog

All notable changes to this project will be documented in this file.

## [1.0.0] - 2025-11-06
### Added
- Architecture finalized: modular pipelines, inference services, Streamlit UI
- Text MVP: DistilBERT classifier, preprocessing, explainability (attention + IG)
- MRI Phase 2: 2.5D CNN with Grad-CAM overlays; synthetic fallback volume
- Wokwi/Arduino vitals streaming: Mock/Serial/WS, live charts, context score
- Reports: HTML/JSON/PDF with vitals summary
- Training: `scripts/train_text.py` (HF Trainer); metrics logging and model registry
- Deployment: Hugging Face Spaces config (`.huggingface.yaml`), `app.py`, Dockerfile
- Documentation: system architecture, credits, presentation script, abstract, poster summary
- Publication assets: poster layout SVG, GitHub summary, submission abstract
- Licensing & metadata: MIT LICENSE, CONTRIBUTING, CITATION.cff, model card

### Notes
- Research-only prototype; not for clinical use
- CPU-friendly defaults; GPU optional for faster MRI Grad-CAM
