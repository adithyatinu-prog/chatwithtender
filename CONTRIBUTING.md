# Contributing to ChatWithTender

Thank you for your interest in contributing!

## Development Setup

```bash
git clone https://github.com/<username>/chatwithtender.git
cd chatwithtender
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
make install
cp .env.example .env
```

## Before Submitting a Pull Request

1. Run linters and type checks: `make lint`
2. Run tests: `make test`
3. Ensure no secrets or personal/confidential tender PDFs are committed (`gitleaks` / `pre-commit`).
4. Add unit tests for new ingestion, retrieval, pipeline, or API behavior.
