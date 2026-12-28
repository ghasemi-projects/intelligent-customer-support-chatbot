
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

## Reproduce the data preparation

After the editable development install, run these commands from the repository root.

```bash
python scripts/download_banking77.py
python scripts/download_clinc150.py
python scripts/validate_datasets.py
```

Run `notebooks/02_data_preparation.ipynb` in the project kernel. It verifies the
checked-in EDA notebook and reconstructs the OOS partitions from the pinned
datasets and [selection manifest](configs/oos_selection.json). IDs are zero-based
within each CLINC split. Rows are ordered by source ID before hashing. Private
reviews, legacy exports and baseline models are unnecessary. Run exploratory
analysis on a copy to preserve the approved notebook fingerprint.

### Dataset attribution

- [BANKING77](https://huggingface.co/datasets/PolyAI/banking77), PolyAI,
  Casanueva et al. (2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Training inputs undergo NFC and whitespace normalization, duplicate consolidation
  and grouped allocation. Official test membership is unchanged.
- [CLINC150 plus](https://huggingface.co/datasets/clinc/clinc_oos), Larson et al.
  (2019), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
  The manifest selects training and validation rows and adds OOS categories.
  Original text and labels are preserved in local exports.

See [dataset configuration](configs/datasets.json) for citations and source revisions.

## Development

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

## Project Status

Under active development.
