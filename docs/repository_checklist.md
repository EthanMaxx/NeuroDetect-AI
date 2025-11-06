# Repository Release Checklist

Project: NeuroDetect-AI

## Structure
- [ ] `app.py` entrypoint present at repo root
- [ ] `app/streamlit_app.py` loads in CPU-only environment
- [ ] `app/services/` inference + serial services available
- [ ] `models/` for text and mri; `models_registry/` exists
- [ ] `datasets/`, `pipelines/`, `utils/`, `components/`, `tests/` present
- [ ] `arduino/wokwi/` contains `sketch.ino` and `diagram.json`

## Dependencies
- [ ] `requirements.txt` pinned and minimal
- [ ] Avoids GPU-only dependencies by default; runs on CPU

## Models
- [ ] `models_registry/text/NeuroDetectText-v1/` contains tokenizer + weights (or placeholder)
- [ ] Optional: MRI weights folder present (or documented as future release)

## Testing
- [ ] `pytest -q` succeeds locally/CI
- [ ] Text tests: inference contract, pipeline eval runs
- [ ] MRI tests: synthetic volume inference + Grad-CAM shapes
- [ ] Serial tests: parsing + range stability

## Documentation
- [ ] `README.md` (setup, Space deploy, Docker, training, disclaimers)
- [ ] `docs/system_architecture.md`, `docs/presentation_script.txt`, `docs/credits.txt`
- [ ] `docs/abstract.md`, `docs/poster_summary.md`, `docs/repository_checklist.md`
- [ ] `LICENSE` (MIT) and `CONTRIBUTING.md`
- [ ] `CITATION.cff` prepared with authors and repo URL

## Deployment
- [ ] `.huggingface.yaml` configured (Streamlit, Python 3.10)
- [ ] CPU defaults in `configs/deployment.yaml`
- [ ] Dockerfile builds and runs `streamlit run app.py`
