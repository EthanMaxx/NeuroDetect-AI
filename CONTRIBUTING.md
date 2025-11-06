# Contributing to NeuroDetect-AI

Thanks for your interest in contributing! This is a research prototype intended for transparent, reproducible experiments. Please follow the steps below.

## How to Contribute
1. Fork the repository
2. Create a feature branch: `git checkout -b feat/your-feature`
3. Make your changes with clear commits and descriptive messages
4. Run tests locally (see Testing below)
5. Open a Pull Request (PR) against `main`
   - Describe the change and motivation
   - Link any related issues or discussions
   - Include screenshots for UI changes if relevant

## Code Style & Linting
- Python 3.10+
- Use `black` and `flake8` (configured via `setup.cfg`)
- Keep functions small, variable names descriptive, and avoid deep nesting
- Add concise, high-value comments for non-obvious logic (no noise comments)

## Dataset Access & Compliance
- Do not commit private or access-controlled datasets
- Respect dataset licenses (e.g., DementiaBank access terms)
- Ensure subject-wise splits for evaluation and avoid data leakage
- Remove or anonymize any PHI if applicable

## Testing
- Install dev dependencies and run:

```bash
pytest -q
```

- Ensure new features include unit tests where feasible
- Keep tests deterministic; use synthetic fallbacks if external data is unavailable

## Issue Reports & Feature Requests
- Use GitHub Issues with a clear title and description
- Include steps to reproduce (for bugs), expected vs. actual behavior, and logs if helpful

## Pull Request Checklist
- [ ] Follows style and passes linting
- [ ] Adds tests or justification if not applicable
- [ ] Updates docs/README where appropriate
- [ ] No secrets or proprietary data included

## Contact
- Open an issue for questions or to propose collaboration.
