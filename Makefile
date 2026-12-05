# Cut support triage costs with Gemini Decision and Gemma (CPU router).
SHELL := /bin/bash
PY := CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ../.venv/bin/python
RUN := cd src &&

.PHONY: demo all setup data spike train bench eval fallback report select live record clean tune tune-eval tune-undeploy

# Offline: use existing evidence; train a local head only if absent.
demo: models/decision_model.pkl results/demo_requests.json
	$(RUN) $(PY) live_demo.py

all: demo

setup: .venv/bin/python
.venv/bin/python:
	uv venv -q .venv --python 3.12
	uv pip install -q --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
	uv pip install -q --python .venv/bin/python -r requirements.txt

# Data is checked in. Fetching/recreating it is deliberately explicit.
data:
	@test -f data/train.csv -a -f data/calib.csv -a -f data/heldout.csv || { printf '%s\n' 'Missing tracked split files; restore them from Git.'; exit 1; }

spike: data/heldout.csv
	$(RUN) $(PY) train.py --spike

models/decision_model.pkl: | data
	@test -x .venv/bin/python || { printf '%s\n' 'Missing .venv; see docs/benchmark.md#run-paths for explicit bootstrap.'; exit 1; }
	@free -g | awk '/Mem:/ { if ($$4+$$6 < 8) { print "free memory < 8 GB, stopping"; exit 1 } }'
	@set -e; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	  mkdir -p "$$tmp/src" "$$tmp/data" "$$tmp/models" "$$tmp/results"; \
	  cp src/config.py src/train.py src/decision_model.py "$$tmp/src/"; \
	  cp data/train.csv data/calib.csv data/heldout.csv "$$tmp/data/"; \
	  CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$(CURDIR)/.venv/bin/python" "$$tmp/src/train.py"; \
	  cp "$$tmp/models/decision_model.pkl" models/decision_model.pkl
train: models/decision_model.pkl

# Explicit fresh CPU retraining; keep evidence separate from the historical results.
.PHONY: reproduce-predictions
REPRODUCTION_DIR ?= results/local-reproduction
reproduce-predictions:
	@test -x .venv/bin/python || { printf '%s\n' 'Missing .venv; see docs/benchmark.md#run-paths for explicit bootstrap.'; exit 1; }
	@free -g | awk '/Mem:/ { if ($$7 < 8) { print "available memory < 8 GB, stopping"; exit 1 } }'
	CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B src/reproduce_predictions.py --output "$(REPRODUCTION_DIR)"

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

# Tuned Flash-Lite baseline (Gemini Enterprise Agent Platform supervised fine-tuning, one job). `prepare` writes the cost estimate and
# stops at the cost gate; `launch` resumes polling if a job already exists (results/tuning/job.json).
tune: data/heldout.csv
	$(RUN) $(PY) tune_flash_lite.py prepare
	$(RUN) $(PY) tune_flash_lite.py launch
tune-eval: results/tuning/job.json
	$(RUN) $(PY) tune_flash_lite.py eval --workers 4
tune-undeploy:
	$(RUN) $(PY) tune_flash_lite.py undeploy

# Standard-library evidence verification works before dependency installation.
.PHONY: verify verify-runtime offline-ready
verify:
	python3 -S -B src/verify_claims.py
	CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -S -B -m unittest discover -s src -p test_verify_claims.py
	CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -S -B -m unittest discover -s src -p test_reproduce_predictions.py
	CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -S -B -m unittest discover -s deploy -p 'test_*.py'

# Runtime fixture tests use the explicitly bootstrapped local scientific dependencies.
verify-runtime:
	@test -x .venv/bin/python || { printf '%s\n' 'Missing .venv; run the explicit setup first.'; exit 1; }
	CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m unittest discover -s src -p test_live_demo.py
	CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -B -m unittest discover -s ui -p test_server.py

# Report reads cached evidence only; no training, fetching or paid API calls.
report:
	$(RUN) $(PY) report.py

results/metrics.json:
	$(RUN) $(PY) report.py

offline-ready:
	@test -x .venv/bin/python || { printf '%s\n' 'Missing .venv; see docs/benchmark.md#run-paths for explicit bootstrap.'; exit 1; }
	$(RUN) $(PY) -c 'from decision_model import load_encoder; load_encoder()'

results/demo_requests.json:
	@printf '%s\n' 'Missing tracked demo requests; restore results/demo_requests.json from Git.'; exit 1
select:
	$(RUN) $(PY) select_demo.py

# Terminal recording of the live demo (script(1) typescript + timing; replay with scriptreplay).
record: models/decision_model.pkl results/demo_requests.json
	mkdir -p results/recording
	script -q -c "cd src && $(PY) live_demo.py" --log-timing results/recording/live_demo.timing results/recording/live_demo.typescript

# Remove only the regenerated local head. Preserve checked-in evidence.
clean:
	rm -f models/decision_model.pkl
