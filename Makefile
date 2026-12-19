.PHONY: install test data gold label app-data

install:
	pip install -e .

test:
	pytest

data:
	python -m sti.load_bitext
	python -m sti.fetch_issues supabase/supabase

gold:
	python -m sti.make_gold

label:
	python -m sti.label_tool

app-data:
	python -m sti.build_app_data
