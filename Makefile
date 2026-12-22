.PHONY: install install-bge test lint eval eval-bge up pull-model

install:
	pip install -r requirements-dev.txt

install-bge:
	pip install -r requirements-bge.txt

test:
	pytest -q

lint:
	ruff check src tests

eval:
	PYTHONPATH=src python -m mrag.evaluate

eval-bge:
	EMBEDDER=bge-m3 GENERATOR=ollama PYTHONPATH=src python -m mrag.evaluate

up:
	docker compose up -d --build

pull-model:
	docker compose exec ollama ollama pull $${OLLAMA_MODEL:-qwen2.5:7b-instruct}
