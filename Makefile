.PHONY: test demo reproduce benchmark figures app check validate release-check

test:
	uv run --frozen pytest -q

demo:
	uv run --frozen python examples/run_demo.py

reproduce:
	uv run --frozen python examples/reproduce_multiscale_case.py

benchmark:
	uv run --frozen python benchmarks/generate_reference_results.py

figures:
	uv run --frozen python scripts/figures/generate_all.py

app:
	uv run --frozen --extra app streamlit run app/dashboard.py

validate:
	uv run --frozen --extra app --group dev python scripts/validate_repository.py

check: validate

release-check: validate
