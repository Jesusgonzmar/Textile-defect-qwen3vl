.PHONY: install test lint audit splits build verify prompts optuna final errors report
install:
	pip install -e ".[dev]"
test:
	pytest
lint:
	ruff check .
audit:
	python -m textile_defect.data.audit_dataset
splits:
	python -m textile_defect.data.splits
build:
	python -m textile_defect.data.build_final_dataset
verify:
	python -m textile_defect.data.verify_splits
prompts:
	python -m textile_defect.evaluation.prompt_validation
optuna:
	python -m textile_defect.training.optuna_search
final:
	python -m textile_defect.evaluation.final_evaluation
errors:
	python -m textile_defect.evaluation.error_analysis
report:
	python -m textile_defect.evaluation.report --update-readme
