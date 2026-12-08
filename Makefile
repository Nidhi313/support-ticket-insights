.PHONY: install test data gold

install:
	pip install -e .

test:
	pytest

data:
	python -m sti.load_bitext
	python -m sti.fetch_issues supabase/supabase

gold:
	python -m sti.make_gold
