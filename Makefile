PYTHON = python
KATALOGI = src/ tests/

.PHONY: install data lint format test tune train all

install:
	pip install -r requirements.txt

data:
	dvc pull

lint:
	ruff check $(KATALOGI)

format:
	ruff format $(KATALOGI)
	ruff check --fix $(KATALOGI)

test:
	pytest tests/ -v

tune: data
	$(PYTHON) -m src.tune

train: data
	$(PYTHON) -m src.train

serve:
	$(PYTHON) -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload

all: lint test train