# Private Cloud Run rehearsal

The supported Cloud Run path is the CPU image built by [`build_rehearsal.sh`](build_rehearsal.sh) using [`Dockerfile.rehearsal`](Dockerfile.rehearsal) and the recorded [CPU service configuration](../results/cloudrun-cpu-2026-12-01/svc-cpu.yaml): 4 vCPU / 16 GiB, 4 Torch threads, instance-based billing, us-central1. The December 1, 2026 rehearsal used this configuration and was torn down. [`service.yaml`](service.yaml) and [`Dockerfile`](Dockerfile) are legacy 2 vCPU request-based proxy artifacts, not the measured deployment. No GPU result exists; GPU instructions below are historical preparation, not part of the current CPU-only plan.

Run the following from the repository root. The build commands only produce local Docker images, with no cloud deployment, IAM, registry push or credential reads. They use anonymous public Docker Hub/PyPI/PyTorch dependencies and require the exact existing local model files. Confirm that the model's terms permit the intended private registry use before transferring an image.

```sh
bash deploy/build_rehearsal.sh cpu   # next27-bench-cpu:local
bash deploy/build_rehearsal.sh l4    # next27-bench-l4:local
python3 -m unittest discover -s deploy -v
```

Both images are `linux/amd64`. The build validates each required encoder file against `deploy/encoder.sha256`, verifies the head against `deploy/model-identity.json`, and copies only the resolved snapshot and explicitly listed files into a temporary context. Provide a different Hugging Face **hub** cache directory as the second argument if needed. The trained historical `models/decision_model.pkl` is gitignored. A fresh local training run may reproduce routing quality, but is not a substitute for the exact hash-pinned historical head; the build requires that original artifact. Loading an alternate or missing model is a hard failure. CPU uses `2.14.1+cpu`, L4 uses `2.14.1+cu126`; model weights, classifier, calibration, abstention threshold, and request path are the same. The CUDA image requires an actual NVIDIA L4 and refuses to start with any other device or if CUDA is unavailable.

Local CPU container smoke test (does not contact Cloud Run):

```sh
docker run --rm --platform linux/amd64 -p 127.0.0.1:8080:8080 next27-bench-cpu:local
# In another terminal, after the process listens:
curl --fail --silent http://127.0.0.1:8080/healthz
curl --fail --silent -H 'Content-Type: application/json' \
  --data '{"text":"How do I locate my card?"}' http://127.0.0.1:8080/decide
```

On an amd64 NVIDIA container-runtime host with an L4, the same smoke test applies to `next27-bench-l4:local` with `docker run --gpus all`. On a machine without an L4, the CUDA image may be built but a successful CUDA request is not verified. Emulated local CPU latency is not a Cloud Run benchmark.

## Deployer handoff

The deployer owns all cloud actions in `YOUR_PROJECT_ID` / `us-central1`; only use private `next27-bench-*` services and the dedicated Artifact Registry repository. Both images serve `$PORT` (default 8080), with `GET /healthz` ready only after the model is loaded. Use a startup probe on this path, not a sample inference. Use 1 concurrent request, at most 1 instance, and matching CPU/memory/Torch thread limits for the two runs where feasible (`TORCH_THREADS=4` by default). Let each revision start untouched, ideally scaled to zero before the first request; do not make test inference calls first. Instance request number 1 is verified, but by itself does not prove platform scale-from-zero. `startup_ms` covers Python process/model initialization, not Cloud Run provisioning; `cold_first_request.e2e_ms` is client-observed and includes any startup wait visible to the client. A verified cold start needs independent zero-instance evidence. Keep minimum instances at zero during overnight tests and delete the temporary service after recording; a warm instance for April is a stage-only option, followed immediately by zero or deletion.

From a Linux/POSIX operator shell, stream an **already obtained** ID token on stdin (with shell tracing disabled) and supply the exact deployed us-central1 `run.app` service origin:

```sh
# The token producer is supplied by the authorized deployer; never pass the token in argv.
authorized_token_producer | python3 deploy/bench_run.py \
  --url "$RUN_URL" --expect-device cpu --out-dir /tmp/next27-bench-cpu
# Repeat with the L4 service origin, --expect-device l4, and a new output directory.
```

`--out-dir` must not exist. The driver never follows redirects, ignores proxy environment settings, sends the token only in the HTTPS `Authorization` header, and fails on unexpected device, model, or an instance/revision change. No retries. The total run is bounded by `--wall-seconds` (default 300); use a larger explicit limit if appropriate, not a shorter or synthetic workload. `requests.jsonl` keeps each row ID, phase, client round-trip duration, returned server compute duration and decision; it never stores source text, request headers or raw response bodies. `summary.json` records the first request separately, excludes five warmups by default, and computes warm p50/p95 over all 1,000 exact existing marked BANKING77 rows (including a warm replay of the first row). Accuracy is top-1 versus the gold queue, coverage is the non-abstention fraction, and retained accuracy is top-1 on non-abstentions. Queue/abstain disagreements and confidence drift are also reported against the pinned local predictions. Do not treat incomplete runs as measurements; partial trace is retained for diagnosis.
