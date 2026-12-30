# Intelligent Banking Customer Support Chatbot

A local banking assistant for 77 English-language intents. It handles multi-turn requests using synthetic SQL Server records.

## Demo

<img src="docs/images/chatbot-demo.jpg" alt="Banking Assistant transfer cancellation conversation" width="600">

Multi-turn transfer cancellation with reference collection, explicit confirmation and simulated execution.

## Features

- Answer banking questions with templates and clarify missing or conflicting details.
- Check transaction status and track card deliveries.
- Simulate card blocking and transfer cancellation after eligibility checks and explicit confirmation.
- Flag potential security incidents, handle out-of-scope requests and collect feedback on replies.

Simulations leave balances, cards and transactions unchanged. All local sessions share one server-configured demo customer without user authentication.

## Architecture

The browser sends requests to FastAPI. The dialogue manager resolves contextual replies before classifying new requests and saves conversation state in SQL Server.

RoBERTa INT8 predicts the intent with temperature-scaled confidence. A separate BGE router accepts requests based on mean cosine similarity to the ten nearest training examples. Confidence does not gate acceptance.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Interface and API | HTML, CSS, JavaScript, Python 3.12, FastAPI, Pydantic |
| Machine learning | scikit-learn, PyTorch, Hugging Face Transformers, ONNX Runtime (CPU) |
| Persistence | SQL Server 2022, SQLAlchemy, pyodbc, Alembic |

## Benchmark results

[Evaluation](notebooks/10_final_model_evaluation.ipynb) covers all 3,080 official BANKING77 test requests before scope rejection, with 40 examples per intent.

| Classifier | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 91.40% | 91.68% | 91.40% | 91.40% | 91.40% |
| DistilBERT ONNX INT8 | 91.20% | 91.62% | 91.20% | 91.20% | 91.20% |
| RoBERTa ONNX INT8 | 93.08% | 93.34% | 93.08% | 93.09% | 93.09% |

**Calibration.** Temperature scaling reduced RoBERTa's expected calibration error (ECE) from **4.69% to 1.69%** without changing predicted classes.

**Out-of-scope detection.** The router accepted 3,030 of 3,080 banking requests and rejected 210 of 212 selected CLINC150 requests. Out-of-scope F1 was **88.98%** and AUROC was **0.9982**.

**Limitations.** Earlier test results informed model development, so the benchmark is not an independent estimate of generalization. Removing 153 training-linked near-duplicates reduced RoBERTa macro F1 by 0.178 percentage points. Typos and unfamiliar phrasing can lead to incorrect routing or rejection of security-sensitive requests.

## Run locally

**A fresh clone cannot run without the frozen model artifacts.** Follow the [Windows setup guide](docs/setup.md) for installation, artifact restoration, database setup and reproduction instructions.

## Data and model attribution

- [BANKING77](https://huggingface.co/datasets/PolyAI/banking77), PolyAI, Casanueva et al. (2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Training data underwent NFC and whitespace normalization, duplicate consolidation and grouped splitting. Official test membership was preserved.
- [CLINC150 plus](https://huggingface.co/datasets/clinc/clinc_oos), Larson et al. (2019), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). AI-assisted review informed the selection. The [selection manifest](configs/oos_selection.json) assigns categories to selected training and validation rows while preserving original text and labels.
- [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base) from Facebook AI was fine-tuned and quantized for intent classification. [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) from BAAI provides embeddings. [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) from Hugging Face was fine-tuned for comparison.

See the [dataset configuration](configs/datasets.json) for source revisions and citations.
