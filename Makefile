.PHONY: install lint format test run clean docker-build docker-run

install:
	uv pip install -e ".[dev]"

lint:
	ruff check app/ tests/

format:
	ruff format app/ tests/

test:
	pytest -v

run:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

docker-build:
	docker build -t healthdocs .

docker-run:
	docker compose up
