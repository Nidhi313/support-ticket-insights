.PHONY: install test data

install:
	pip install -e .

test:
	pytest

data:
	python -m sti.load_bitext
