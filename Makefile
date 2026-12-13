.PHONY: test eval pairs demo serve clean

test:
	python3 -m unittest discover -s tests -v

eval:
	python3 evals/run_evals.py

pairs:
	python3 scripts/build_verifier_pairs.py

demo:
	python3 -m citecheck.cli demo

serve:
	python3 -m citecheck.cli serve --port 8000

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
