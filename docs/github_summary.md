# 🧠 NeuroDetect-AI — Multimodal Explainable Dementia Screening

NeuroDetect-AI is a research prototype for transparent risk screening from language (Text) and brain MRI, with a live vitals panel for contextual signals. It separates training from inference, provides explainability (Integrated Gradients, Grad-CAM), and ships with a CPU-friendly Streamlit UI suitable for Hugging Face Spaces.

## Key Features
- Text (DistilBERT) + MRI (2.5D CNN) + Vitals (Wokwi/Arduino)
- Explainable AI: attention/IG for text, Grad-CAM for MRI
- Streamlit UI: uploads, visualizations, and downloadable reports (HTML/JSON/PDF)
- Modular pipelines and datasets; synthetic fallbacks for demos/CI

## Tech Stack
- Streamlit, PyTorch, Hugging Face Transformers, MONAI, Captum
- NiBabel, pydicom, scikit-learn, NumPy, pandas
- Hugging Face Spaces + optional Docker

## Deployment
- Demo Space: <SPACE_URL_PLACEHOLDER>

## Suggested Tags
`AI`, `Biomedical`, `ExplainableAI`, `DeepLearning`, `Streamlit`, `HuggingFace`, `Healthcare`, `MRI`, `Transformer`

## Repo Metadata (example)
- Tagline: "Multimodal, explainable dementia screening — text + MRI + vitals"
- About: "Research-only prototype with transparent outputs and CPU-friendly deployment"
