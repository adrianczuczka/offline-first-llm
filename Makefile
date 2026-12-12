.PHONY: test eval-mock eval-check

PYTHONPATH := src:.

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -v

eval-mock:
	PYTHONPATH=$(PYTHONPATH) python3 -m evals.runner --backend mock --dataset evals/datasets/v0_benchmark.jsonl --output /tmp/offline_first_mock_eval.json

eval-check:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest tests.test_dataset_integrity -v
