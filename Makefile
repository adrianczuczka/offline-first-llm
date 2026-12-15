.PHONY: test eval-mock eval-dev-mock build-datasets eval-check sft-poc-dryrun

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

sft-poc-dryrun:
	PYTHONPATH=$(PYTHONPATH) python3 -m data.probe_base_model --backend mock --output /tmp/mock_probe_traces.jsonl
	PYTHONPATH=$(PYTHONPATH) python3 -m data.build_sft_dataset --probe-traces /tmp/mock_probe_traces.jsonl --target-size 5000 --output-dir /tmp/sft_poc_v1
	PYTHONPATH=$(PYTHONPATH) python3 -m data.validate_sft_dataset --train /tmp/sft_poc_v1/train.jsonl --val /tmp/sft_poc_v1/val.jsonl
