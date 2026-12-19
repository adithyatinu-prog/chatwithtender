.PHONY: install run ui test lint format eval docker

install:
	pip install -e ".[dev]"

run:
	uvicorn chatwithtender.api.main:app --host 0.0.0.0 --port 8000 --reload

ui:
	streamlit run src/chatwithtender/ui/app.py --server.port 8501

test:
	pytest --cov=chatwithtender --cov-report=term-missing

lint:
	ruff check src tests
	ruff format --check src tests
	mypy src

format:
	ruff check --fix src tests
	ruff format src tests

eval:
	python -m chatwithtender.evals.run_eval

docker:
	docker compose up --build
