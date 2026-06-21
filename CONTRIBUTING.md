# Contributing to MT-OPMNet

Thanks for your interest in improving this project.

## Current Scope

This repository contains the reference implementation (model, analytical
signal/channel model, training, and evaluation) together with the figures and
documentation for the accompanying manuscript.

Useful contributions include:

- bug fixes and reproducibility improvements,
- additional unit tests,
- documentation improvements,
- packaging and CI suggestions.

Please run the test suite before opening a pull request:

```bash
pip install -e ".[dev]"
pytest -q
```

## Before You Open an Issue

Please include:

1. a clear title,
2. expected behavior,
3. observed behavior,
4. any relevant references (paper section, figure, or equation).

## Pull Request Guidelines

- Keep changes focused and atomic.
- Use clear commit messages in imperative tense.
- Update documentation when behavior or structure changes.
- Avoid adding large binaries to the repository.

## Style Guidelines

- Use readable Markdown headings and short sections.
- Prefer explicit wording over implied assumptions.
- Keep terminology consistent (e.g., OSNR, MFI, AAH, CAAM).

## Code of Conduct

By participating, you agree to maintain a respectful and constructive environment.

## Licensing

By submitting a contribution, you agree that your contribution is licensed under the [MIT License](LICENSE).
