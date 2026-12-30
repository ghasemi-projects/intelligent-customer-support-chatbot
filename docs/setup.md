# Local demo setup

Use Python 3.12, SQL Server 2022 Express and Microsoft ODBC Driver 18 for SQL Server. Run PowerShell from the repository root after cloning. The frozen deployment configuration hash requires a CRLF checkout of `configs/model_deployment.json`.

```powershell
git clone -c core.autocrlf=true https://github.com/ghasemi-projects/intelligent-customer-support-chatbot.git
cd intelligent-customer-support-chatbot
py -3.12 -m venv .venv-runtime
.\.venv-runtime\Scripts\Activate.ps1
python -m pip install -e ".[runtime,database,api]"
python -m pip check
```

## Required model files

The repository provides no download link for the frozen classifier. Git excludes the trained weights, reference index and datasets. A fresh clone alone cannot start the chatbot.

1. Obtain the frozen fine-tuned classifier package for run `roberta-1-379e864bcf070693`. Place exactly the files listed under `sha256` in [model_deployment.json](../configs/model_deployment.json) in `artifacts/roberta/optimization/onnx-int8/inference/`. The upstream base model cannot substitute for this package.
2. Restore `artifacts/advanced_oos/bge/` and `artifacts/advanced_oos/index.npy` from the package specified by the [routing configuration](../configs/oos_deployment.json). Alternatively, with the frozen `data/processed/banking77/transformer_train.parquet` available, run `python scripts/prepare_routing.py prepare` to fetch the pinned BGE files and rebuild the index.

## Database and server

Create an empty `BankingChatbot` database on `localhost\SQLEXPRESS` with compatibility level 160 and default schema `dbo` for the connecting user. Keep these environment variables in the same PowerShell session as the server. The example uses Windows authentication with `DB_USER` and `DB_PASSWORD` unset. Trust the local self-signed certificate only on this development instance.

```powershell
$env:DB_SERVER = 'localhost\SQLEXPRESS'
$env:DB_NAME = 'BankingChatbot'
$env:DB_TRUST_SERVER_CERTIFICATE = 'yes'
python -m alembic upgrade head
python scripts/seed_database.py
```

Seed once before starting conversations. Look up the active demo customer in `BankingChatbot` with `SELECT customer_id FROM dbo.customers WHERE customer_ref = 'CUS-001'`. Enter the numeric ID at the prompt. The server checks the migration revision and customer status at startup.

```powershell
$env:LOCAL_DEMO_ENABLED = '1'
$env:DEMO_CUSTOMER_ID = Read-Host 'Customer ID for CUS-001'
python -m uvicorn customer_support.api.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers --no-access-log
```

Use one worker to load one copy of the models. Disabling proxy headers keeps the API's loopback check tied to the connecting client. Do not expose the demo through a reverse proxy or tunnel. All local callers share the same active customer without authentication.

Open the [chat interface](http://127.0.0.1:8000/) or [API documentation](http://127.0.0.1:8000/docs). Use `GET /ready` to check initialization. Keep the server on loopback and use fictional data only. Never enter credentials or full card numbers.

## Reproduce the data and classifier

For data preparation, open a separate PowerShell session at the repository root. Keep the development dependencies separate from the runtime.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/download_banking77.py
python scripts/download_clinc150.py
python scripts/validate_datasets.py
python -m jupyter notebook notebooks/02_data_preparation.ipynb
```

Run all cells in the development environment. Preparation checks the original EDA notebook fingerprint and uses the [selection manifest](../configs/oos_selection.json). Leave the checked-in EDA notebook unchanged. Return to the runtime environment for BGE reconstruction.

[RoBERTa training](../notebooks/11_roberta_training.ipynb) and [ONNX optimization](../scripts/optimize_roberta.py) document the classifier build. A new training run may produce different fingerprints and will fail the frozen deployment checks.
