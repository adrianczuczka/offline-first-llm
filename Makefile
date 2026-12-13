.PHONY: test eval-mock eval-dev-mock build-datasets eval-check

PYTHONPATH := src:.

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -v

eval-mock:
	PYTHONPATH=$(PYTHONPATH) python3 -m evals.runner --backend mock --dataset evals/datasets/v1_test.jsonl --output /tmp/offline_first_mock_test_eval.json

eval-dev-mock:
	PYTHONPATH=$(PYTHONPATH) python3 -m evals.runner --backend mock --dataset evals/datasets/v0_dev.jsonl --output /tmp/offline_first_mock_dev_eval.json

build-datasets:
	PYTHONPATH=$(PYTHONPATH) python3 -m evals.build_datasets

eval-check:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest tests.test_dataset_integrity -v
