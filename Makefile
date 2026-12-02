# T1 demo: Gemma decision model for routing customer requests. CPU only.
SHELL := /bin/bash
PY := CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 ../.venv/bin/python
RUN := cd src &&

.PHONY: demo all setup data spike train bench eval fallback report select live record clean tune tune-eval tune-undeploy

# One command: build whatever is missing, then run the live demo.
demo: results/metrics.json results/demo_requests.json
	$(RUN) $(PY) live_demo.py

all: demo

setup: .venv/bin/python
.venv/bin/python:
	uv venv -q .venv --python 3.12
	uv pip install -q --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
	uv pip install -q --python .venv/bin/python -r requirements.txt

data/heldout.csv: | setup
	$(RUN) $(PY) prepare_data.py
data: data/heldout.csv

spike: data/heldout.csv
	$(RUN) $(PY) train.py --spike

models/decision_model.pkl results/predictions_gemma.csv: data/heldout.csv
	@free -g | awk '/Mem:/ { if ($$4+$$6 < 8) { print "free memory < 8 GB, stopping"; exit 1 } }'
	$(RUN) $(PY) train.py
train: models/decision_model.pkl

results/latency_gemma_local.json: models/decision_model.pkl
	$(RUN) $(PY) bench_latency.py
bench: results/latency_gemma_local.json

# API runs are cached per row in results/api/*.jsonl; re-running only calls rows not yet cached.
eval: data/heldout.csv
	$(RUN) $(PY) api_eval.py flash_lite_zero --workers 4
	$(RUN) $(PY) api_eval.py flash_lite_few --workers 4
	$(RUN) $(PY) api_eval.py flash_zero --workers 4
	$(RUN) $(PY) api_eval.py gemma_hosted_zero --workers 2

fallback: results/predictions_gemma.csv
	$(RUN) $(PY) api_eval.py flash_lite_zero --ids ../results/abstained_ids.csv --out ../results/api/fallback_heldout.jsonl --workers 4

# Tuned Flash-Lite baseline (Vertex AI supervised fine-tuning, one job). `prepare` writes the cost estimate and
# stops at the cost gate; `launch` resumes polling if a job already exists (results/tuning/job.json).
tune: data/heldout.csv
	$(RUN) $(PY) tune_flash_lite.py prepare
	$(RUN) $(PY) tune_flash_lite.py launch
tune-eval: results/tuning/job.json
	$(RUN) $(PY) tune_flash_lite.py eval --workers 4
tune-undeploy:
	$(RUN) $(PY) tune_flash_lite.py undeploy

results/metrics.json: results/predictions_gemma.csv results/latency_gemma_local.json
	$(MAKE) eval fallback
	$(RUN) $(PY) report.py
report: results/metrics.json

results/demo_requests.json: results/metrics.json
	$(RUN) $(PY) select_demo.py
select: results/demo_requests.json

# Terminal recording of the live demo (script(1) typescript + timing; replay with scriptreplay).
record: results/metrics.json results/demo_requests.json
	mkdir -p results/recording
	script -q -c "cd src && $(PY) live_demo.py" --log-timing results/recording/live_demo.timing results/recording/live_demo.typescript

# Removes derived outputs only. Keeps data/raw, embeddings cache and the paid API caches (results/api, spend.jsonl).
clean:
	rm -f models/decision_model.pkl models/decision_model.json results/predictions_gemma.csv results/abstained_ids.csv \
	  results/train_info.json results/latency_gemma_local.* results/metrics.json results/comparison.md \
	  results/coverage_curve.* results/cascade_dial.csv results/demo_requests.json numbers.md
