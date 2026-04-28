# MLForge Makefile
# All commands are free — no paid services required

.PHONY: install data train serve ui monitor test lint docker-up docker-down clean help

# default python — override with: make train PYTHON=python3.11
PYTHON ?= python3
PYTHONPATH := $(shell pwd)

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install all dependencies
	pip install -r requirements.txt
	@echo "✓ Dependencies installed"
	@echo "  Start MLflow server with: make mlflow"

data: ## Generate sample dataset
	$(PYTHON) data/generate_sample.py
	@echo "✓ sample.csv generated in data/"

mlflow: ## Start local MLflow tracking server (free, local)
	@echo "Starting MLflow server at http://localhost:5000 ..."
	mlflow server \
		--host 0.0.0.0 \
		--port 5000 \
		--backend-store-uri sqlite:///mlforge_meta.db \
		--default-artifact-root ./mlruns

train: ## Run training pipeline on sample data
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -c "\
import pandas as pd; \
from sklearn.model_selection import train_test_split; \
from pipeline.ingestion import split_features_target; \
from pipeline.feature_engineering import FeatureEngineer; \
from pipeline.trainer import train_all_models; \
from pipeline.evaluator import evaluate_models, results_to_dataframe; \
from pipeline.profiler import profile_dataset; \
from monitoring.drift_monitor import store_reference_data; \
import pickle; \
from config.settings import MODEL_DIR; \
df = pd.read_csv('data/sample.csv'); \
X, y = split_features_target(df, 'default'); \
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y); \
fe = FeatureEngineer(target_col='default'); \
X_tr = fe.fit_transform(X_train, y_train); \
X_te = fe.transform(X_test); \
trained = train_all_models(X_tr, y_train, cv_folds=5); \
results, best = evaluate_models(trained, X_te, y_test); \
print(results_to_dataframe(results).to_string()); \
print(f'Best: {best.name}'); \
fe.save(MODEL_DIR / 'feature_engineer.pkl'); \
open(MODEL_DIR / f'best_model_{best.name.lower()}.pkl', 'wb').write(pickle.dumps(best.model)); \
store_reference_data(X_train); \
print('Models saved to models/')"

serve: ## Start FastAPI prediction server
	PYTHONPATH=$(PYTHONPATH) uvicorn serving.app:app \
		--host 0.0.0.0 \
		--port 8000 \
		--reload

ui: ## Launch Streamlit dashboard
	PYTHONPATH=$(PYTHONPATH) streamlit run ui/app.py \
		--server.port 8501 \
		--server.address 0.0.0.0

monitor: ## Run a drift check against sample data (simulates production data)
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -c "\
import pandas as pd; \
import numpy as np; \
from monitoring.drift_monitor import run_drift_check; \
from monitoring.alerts import send_drift_alert; \
df = pd.read_csv('data/sample.csv'); \
# simulate drift by shifting some columns \
prod = df.sample(200, random_state=99).copy(); \
prod['credit_score'] = prod['credit_score'] * 0.7; \
prod['debt_to_income_ratio'] = prod['debt_to_income_ratio'] * 2.0; \
result = run_drift_check(prod); \
if 'error' in result: \
    print(result['error']); \
else: \
    print(result['summary_df'].to_string()); \
    if result['overall_drift']: \
        send_drift_alert(result['n_features_drifted'], result['n_features_checked'], [])"

test: ## Run all tests
	PYTHONPATH=$(PYTHONPATH) pytest tests/ -v --tb=short

test-fast: ## Run tests excluding slow integration tests
	PYTHONPATH=$(PYTHONPATH) pytest tests/ -v --tb=short \
		-k "not test_load_csv" -x

coverage: ## Run tests with coverage report
	PYTHONPATH=$(PYTHONPATH) pytest tests/ \
		--cov=pipeline --cov=validation --cov=monitoring \
		--cov-report=html --cov-report=term-missing

lint: ## Run linters
	flake8 pipeline/ serving/ registry/ monitoring/ validation/ config/ \
		--max-line-length=120 --ignore=E501,W503
	@echo "✓ Linting passed"

format: ## Auto-format code
	black pipeline/ serving/ registry/ monitoring/ validation/ config/ ui/ tests/
	isort pipeline/ serving/ registry/ monitoring/ validation/ config/ ui/ tests/

docker-up: ## Start all services with docker-compose
	docker-compose up --build -d
	@echo "Services starting..."
	@echo "  MLflow UI: http://localhost:5000"
	@echo "  API:       http://localhost:8000"
	@echo "  Dashboard: http://localhost:8501"

docker-down: ## Stop all docker-compose services
	docker-compose down

docker-logs: ## View logs from all containers
	docker-compose logs -f

clean: ## Remove generated files (keeps source)
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache htmlcov .coverage
	@echo "✓ Cleaned"
