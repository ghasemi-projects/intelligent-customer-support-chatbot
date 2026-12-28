
# Intelligent Customer Support Chatbot

A task-oriented customer support chatbot focused on transformer-based intent classification, confidence calibration, out-of-scope detection, and multi-turn dialogue management.

## Project Objectives

- Compare classical machine learning and transformer-based models.
- Fine-tune pretrained transformers for intent classification.
- Evaluate model generalization, robustness, and calibration.
- Implement context-aware dialogue management.
- Integrate the selected model with a REST API and database.

## Planned Technology Stack

- Python
- NumPy, Pandas, Scikit-learn
- PyTorch, Hugging Face Transformers
- FastAPI, Pydantic
- SQL Server, SQLAlchemy
- HTML, CSS, JavaScript
- Pytest, Ruff
- Docker, GitHub Actions

## Installation

Requires Python 3.12 for local development.

```bash
git clone https://github.com/ghasemi-projects/intelligent-customer-support-chatbot.git
cd intelligent-customer-support-chatbot
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install development dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Development

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

## Project Status

Under active development.
