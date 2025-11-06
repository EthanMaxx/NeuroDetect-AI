# NeuroDetect-AI

> Version: v1.0.0 · Release date: 2025-11-06 · Demo: <YOUR_HUGGING_FACE_SPACE_URL> · DOI: <PENDING_ZENODO_DOI>

Research prototype exploring multi-modality neurodegenerative risk detection with a Text MVP and MRI Phase 2, unified in a Streamlit app with explainability. See `CITATION.cff` for citation metadata.

## Quickstart (Local)

1. Python 3.10+ recommended
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

## Train DistilBERT (Text)

CPU (small demo):

```bash
python scripts/train_text.py --data_path data/samples/sample_texts.csv \
  --output_dir models_registry/text/NeuroDetectText-v1 \
  --epochs 1 --batch_size 8 --max_length 256
```

Colab GPU (suggested):

```python
!pip install -q -r requirements.txt
!python scripts/train_text.py --data_path data/samples/sample_texts.csv \
  --output_dir models_registry/text/NeuroDetectText-v1 \
  --epochs 3 --batch_size 16 --max_length 256
```

## Deployment — Hugging Face Spaces (Streamlit)

- Create a new Space (Streamlit template)
- Upload the repository files or connect to GitHub
- Ensure `app.py` exists at repo root (entrypoint)
- Hardware: CPU is sufficient for Text demo; GPU optional for MRI Grad-CAM speed
- Secrets: none required for public datasets; optional `HF_TOKEN` for pushing models

## Deployment — Docker

```bash
docker build -t neurodetect-ai .
docker run -p 8501:8501 neurodetect-ai
```
Then open `http://localhost:8501`.

## Model Export to Hugging Face Hub (optional)

```bash
python scripts/export_models.py --model_dir models_registry/text/NeuroDetectText-v1 \
  --repo_id yourname/NeuroDetectText-v1 --private --token $HF_TOKEN
```

## Notes
- Models load from `models_registry/` if present; otherwise pretrained defaults or safe fallbacks.
- MRI supports a synthetic dummy volume when no file is provided.

## Disclaimers
This is a research prototype, not a medical device. No PHI. Subject-wise splits and calibration documentation recommended for any study.
