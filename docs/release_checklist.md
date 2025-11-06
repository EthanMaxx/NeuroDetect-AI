# Release QA Checklist — v1.0.0

## Functionality
- [ ] App boots on CPU (Space + local): `streamlit run app.py`
- [ ] Text: input → risk score → attention/IG → report downloads
- [ ] MRI: upload/synthetic → risk score → Grad-CAM overlays → PNG/JSON
- [ ] Vitals: Mock streaming for ≥1 min; Context Score visible

## Documentation
- [ ] README: version banner, Space URL, DOI placeholder
- [ ] `docs/*`: architecture, credits, presentation, abstract, poster summary/layout
- [ ] `models_registry/model_card.md` aligns with README
- [ ] `CITATION.cff` metadata correct

## Hygiene
- [ ] `.gitignore` and `.gitattributes` present
- [ ] `.github/` templates added (issues, PR, funding)
- [ ] `CHANGELOG.md` present with 1.0.0

## Models
- [ ] `models_registry/text/NeuroDetectText-v1/` exists (weights/tokenizer or placeholder)
- [ ] (Optional) MRI weights registered or noted as future release

## Deployment
- [ ] `.huggingface.yaml` configured; Space builds
- [ ] Docker image builds and runs locally
