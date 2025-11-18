# Makefile for Sign Language Translator

.PHONY: help install test lint format clean run-web run-demo collect train

help:
	@echo "Sign Language Translator - Available commands:"
	@echo ""
	@echo "  make install      - Install dependencies"
	@echo "  make test         - Run tests"
	@echo "  make lint         - Run linters"
	@echo "  make format       - Format code"
	@echo "  make clean        - Clean build artifacts"
	@echo "  make run-web      - Run web interface"
	@echo "  make run-demo     - Run inference demo"
	@echo "  make collect      - Collect training data"
	@echo "  make train        - Train model"
	@echo ""

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"

test:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term

test-quick:
	pytest tests/ -v

lint:
	flake8 src/ tests/ --max-line-length=100
	mypy src/ --ignore-missing-imports

format:
	black src/ tests/ scripts/ web/
	isort src/ tests/ scripts/ web/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.log" -delete
	rm -rf build/ dist/ *.egg-info htmlcov/ .pytest_cache/ .mypy_cache/

run-web:
	streamlit run web/app.py

run-demo:
	python scripts/inference_demo.py

collect:
	python scripts/collect_data.py --all --samples 30

train:
	python scripts/train_model.py --epochs 100

generate-docs:
	python scripts/generate_sample_data.py

# Development shortcuts
dev-setup: install-dev
	@echo "Development environment ready!"

dev-test: format lint test
	@echo "All checks passed!"

# Docker commands (if using Docker)
docker-build:
	docker build -t sign-language-translator .

docker-run:
	docker run -p 8501:8501 sign-language-translator

# CI/CD
ci: lint test
	@echo "CI checks passed!"
