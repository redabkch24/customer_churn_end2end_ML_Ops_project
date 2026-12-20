# Telco Customer Churn: End-to-End MLOps

An end-to-end machine learning project that predicts whether a telecom customer is likely to churn. It includes data validation and preparation, model tuning and evaluation, MLflow tracking, a FastAPI prediction service, Prometheus/Grafana monitoring, Docker packaging, automated tests, and GitHub Actions workflows.

## Project workflow

~~~mermaid
flowchart LR
    A[Raw CSV] --> B[Great Expectations validation]
    B --> C[Preprocessing]
    C --> D[Feature engineering]
    D --> E[Stratified train/test split]
    E --> F[Optuna tuning on training data with cross-validation]
    F --> G[Train final XGBoost model]
    G --> H[Evaluate once on held-out test data]
    G --> I[Log model and metadata to MLflow]
    I --> J[Load latest model for prediction]
    J --> K[FastAPI prediction API]
    L[GitHub push or pull request] --> M[CI: tests and Docker build]
    M --> N[CD: publish image to GHCR after successful CI]
~~~

## Repository layout

~~~text
.
├── data/
│   ├── raw/                   # Input dataset; not tracked by Git
│   └── processed/             # Generated processed dataset; not tracked
├── mlruns/                    # MLflow model and run artifacts used by serving
├── src/
│   ├── churn_project/
│   │   ├── config.py          # Shared paths and workflow defaults
│   │   ├── data/              # Loading, validation, preprocessing, splitting
│   │   ├── features/          # Encoding and feature engineering
│   │   └── models/            # Tuning, training, evaluation
│   ├── scripts/
│   │   └── run_pipeline.py    # Full training pipeline entry point
│   └── serving/
│       ├── predict.py         # Loads newest compatible MLflow model and predicts
│       ├── api.py             # FastAPI prediction and metrics endpoints
│       └── predict.py         # Model loading and prediction logic
├── monitoring/
│   ├── metrics.py             # Prometheus metric definitions
│   └── prometheus/            # Prometheus scrape configuration
├── tests/                     # Unit tests for data preparation and splitting
├── .github/workflows/
│   ├── ci.yaml                # Tests and Docker image build
│   └── cd.yaml                # Publishes image to GHCR after CI succeeds
├── dockerfile
└── requirements.txt
~~~

## Requirements

- Python 3.11
- Docker Desktop with its Linux container engine, for local container builds
- GitHub repository and GHCR package access, for the image publishing workflow

The main Python dependencies are FastAPI, Uvicorn, Prometheus Client, Great Expectations, MLflow, NumPy, Optuna, pandas, PyYAML, scikit-learn, and XGBoost. The exact versions are listed in requirements.txt. Pytest is installed separately for local tests and by the CI workflow.

## Dataset

Place the Telco churn CSV at:

~~~text
data/raw/data.csv
~~~

The default target column is Churn. The source CSV is excluded from Git, so provide the dataset locally before running training. The pipeline also accepts a different input file and target through command-line arguments.

## Local setup

Run these commands from the repository root in PowerShell:

~~~powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pytest==8.4.2
~~~

If PowerShell blocks virtual-environment activation, use your normal Python installation or follow your local PowerShell execution policy settings.

## Tests

Run the current unit tests:

~~~powershell
python -m pytest -q tests/
~~~

They check preprocessing, binary and multi-category feature encoding, and stratified train/test splitting. They do not retrain the model or load MLflow artifacts.

## Run the training pipeline

~~~powershell
python -m src.scripts.run_pipeline
~~~

Default settings in src/churn_project/config.py include:

- Input CSV: data/raw/data.csv
- Target: Churn
- Test fraction: 0.20, with stratification
- Random seed: 42
- Default classification threshold: 0.50
- Optuna: 30 trials, scored by mean churn recall across 5 stratified folds

Optuna tuning uses only the training split. The held-out test split is used for final evaluation. To override defaults:

~~~powershell
python -m src.scripts.run_pipeline --input data/raw/data.csv --target Churn --test_size 0.2 --threshold 0.5 --n_trials 5
~~~

The pipeline validates and preprocesses the input, builds features, tunes and trains an XGBoost classifier, evaluates accuracy, precision, recall, F1, ROC-AUC and a confusion matrix, then logs the run to MLflow. It also writes a processed CSV under data/processed/.

## MLflow tracking

The tracking database is mlflow.db and model/run artifacts are stored under mlruns/. The pipeline logs the model, best tuning parameters, run parameters, test metrics, confusion matrix, and feature column list.

To open the MLflow UI from the project root:

~~~powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
~~~

Then visit http://127.0.0.1:5000.

Serving uses the newest compatible model artifact found under mlruns/ and the matching feature_columns.txt from that model's run. Keep both parts of the model/run artifact pair available in the Docker build context.

## Make a prediction

Run the example customer in predict.py:

~~~powershell
python -m src.serving.predict
~~~

The result includes the predicted class, label, churn probability, and threshold.

## Run the FastAPI service

~~~powershell
uvicorn src.serving.api:app --reload --port 8000
~~~

Open http://localhost:8000/docs. The API exposes `/health`, `/predict`, and `/metrics`.

## Prometheus and Grafana monitoring

The API exposes Prometheus metrics at `http://localhost:8000/metrics`. The metrics include prediction requests, errors, prediction results, and latency.

Start the local monitoring stack:

~~~powershell
docker compose up --build
~~~

Open FastAPI at http://localhost:8000/docs, Prometheus at http://localhost:9090, and Grafana at http://localhost:3000. Configure Grafana with the Prometheus URL `http://prometheus:9090`.

## Docker

The repository currently names the Dockerfile in lowercase as dockerfile. Build with an explicit file path:

~~~powershell
docker build -f dockerfile -t customer-churn-app:local .
docker run --rm -p 8000:8000 customer-churn-app:local
~~~

Open http://localhost:8000/docs and stop the container with Ctrl+C.

The image installs requirements.txt, copies src/, monitoring/, and mlruns/, and starts the FastAPI service. It serves the existing trained model; it does not run the training pipeline inside the container.

The repository uses a lowercase `dockerfile`, so Docker commands and GitHub workflows use `-f dockerfile` explicitly.

## CI and continuous delivery

The CI workflow runs on pushes and pull requests. It installs dependencies, runs the unit tests, and builds the Docker image.

The CD workflow listens for a successful CI run on the master branch, then tags and pushes the image to GitHub Container Registry (GHCR). It publishes the image; it does not deploy or start it on a cloud service.

The workflows can be enabled or disabled from the repository's Actions tab. If disabled, they remain in the repository but do not run. The CD workflow requires packages: write permission and repository write access under the GHCR package's Manage Actions access settings. GHCR visibility is controlled separately in the package settings.

## Current scope and next improvements

This project currently demonstrates an offline training workflow, a local FastAPI prediction service, and Prometheus/Grafana service monitoring. It does not yet include production cloud deployment, live model/data drift monitoring, or a test that loads the saved model and exercises end-to-end prediction.

Possible next improvements:

1. Add prediction and model-artifact loading tests using a mocked model.
2. Add input validation for the serving form and user-friendly error display.
3. Add a batch monitoring report for input quality and prediction rates; live accuracy requires later customer outcomes.
4. Document the evaluation results from the latest MLflow run.
5. If deploying, choose a hosting service and add deployment separately from image publishing.
