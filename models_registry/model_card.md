# Model Card — NeuroDetect-AI

## Models
- NeuroDetectText-v1 (Text)
- NeuroDetectMRI-v1 (MRI)

## Overview
- Purpose: Research prototype for explainable neurodegenerative risk screening.
- Architecture:
  - Text: DistilBERT sequence classifier (binary) with attention + Integrated Gradients.
  - MRI: 2.5D CNN over axial slice stacks with Grad-CAM overlays.
- Inputs/Outputs:
  - Text input: transcript (string). Output: risk score, class probabilities, token-level explanations.
  - MRI input: NIfTI (.nii/.nii.gz). Output: risk score, probabilities, Grad-CAM heatmaps for representative stacks.

## Training Data
- Text: ADReSS Challenge (2020/2021) and/or DementiaBank-style transcripts (access-controlled). Synthetic sample available for demo.
- MRI: OASIS/IXI (public). Synthetic dummy volume for demo/CI.

## Intended Use & Limitations
- Intended for research only; not a clinical device. Do not use for diagnosis or patient management.
- Outputs are sensitive to dataset shifts, transcription quality, and acquisition protocols.
- Subject-wise splits and calibration are recommended for any formal evaluation.

## Evaluation
- Target metrics (text): AUROC ≥ 0.75 on held-out folds (dataset-dependent).
- Additional metrics: AUPRC, F1, expected calibration error (ECE).
- Qualitative: token heatmaps (IG/attention) and Grad-CAM overlays for MRI slices.

## Ethical Considerations
- No PHI should be used. Follow dataset licenses and access policies.
- Assess fairness and domain shift; avoid deployment without clinical validation.
- Provide transparent explanations and document thresholds/calibration for any study.

## Citation
- See `CITATION.cff` for citation metadata.
