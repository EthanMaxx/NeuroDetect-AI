# System Architecture

- Modalities: Text (MVP), MRI (Phase 2)
- Unified Streamlit UI with explainability and vitals context panel
- Training pipelines separated from inference; reproducible configs

## High-level Flow
1) User selects modality → uploads input (Text transcript or MRI NIfTI)
2) Inference service dispatches:
   - Text: preprocess → DistilBERT → attention + IG
   - MRI: preprocess → 2.5D CNN → Grad-CAM overlays
3) Outputs: risk score, probabilities, explanations, vitals context score
4) Exports: HTML/JSON/PDF report

## Key Modules
- `app/streamlit_app.py`: UI, tabs, vitals live charts
- `app/services/inference_service.py`: text/mri predict orchestration
- `models/text/*`: DistilBERT wrapper + explainability (IG/attention)
- `models/mri/*`: 2.5D CNN + Grad-CAM hooks
- `utils/*`: IO, preprocessing, metrics
- `pipelines/*`: training/eval stubs
- `datasets/*`: loaders for text and MRI
- `components/*`: UI components and report builders

## Explainability
- Text: token attention approximation + Captum Integrated Gradients
- MRI: Grad-CAM over last conv, normalized overlays

## Wokwi/Arduino
- `arduino/wokwi/*`: Uno sketch outputs JSON HR/Temp/RT every 2s
- `scripts/ws_bridge.py`: mock WS server that emits vitals JSON

## Deployment
- Hugging Face Spaces: `app.py` entrypoint
- Dockerfile for reproducibility
