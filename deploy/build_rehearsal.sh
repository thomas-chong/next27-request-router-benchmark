#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  cpu) backend=cpu ;;
  l4) backend=cu126 ;;
  *) printf 'usage: bash %s {cpu|l4} [HF_HUB_CACHE_DIRECTORY]\n' "$0" >&2; exit 2 ;;
esac
target=$1
here=$(cd -- "$(dirname -- "$0")" && pwd)
demo=$(dirname -- "$here")
cache=${2:-${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}}
read -r repo revision head < <(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["encoder"].replace("/","--"), d["encoder_revision"], d["head_sha256"])' "$here/model-identity.json")
snapshot="$cache/models--$repo/snapshots/$revision"
[[ -d "$snapshot" ]] || { printf 'Missing pinned local encoder snapshot: %s\n' "$snapshot" >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/context/encoder" "$work/docker"
# Force anonymous public dependency pulls. Never load the operator's Docker config.
printf '{"auths":{"https://index.docker.io/v1/":{}}}\n' > "$work/docker/config.json"
context="$work/context"
while read -r _ rel; do
  [[ -f "$snapshot/$rel" ]] || { printf 'Missing pinned encoder file: %s\n' "$rel" >&2; exit 1; }
  install -D -m 0644 -- "$snapshot/$rel" "$context/encoder/$rel"
done < "$here/encoder.sha256"
(cd -- "$context/encoder" && sha256sum --check --quiet --strict "$here/encoder.sha256")
install -m 0644 -- "$demo/models/decision_model.pkl" "$context/decision_model.pkl"
(cd -- "$context" && printf '%s  decision_model.pkl\n' "$head" | sha256sum --check --quiet --strict)
install -m 0644 -- "$demo/src/config.py" "$demo/src/decision_model.py" "$here/Dockerfile.rehearsal" \
  "$here/rehearsal_server.py" "$here/inference-requirements.txt" "$here/model-identity.json" "$context/"
env -u DOCKER_CONTEXT -u DOCKER_HOST -u BUILDX_BUILDER docker --config "$work/docker" --host unix:///var/run/docker.sock \
  build --platform linux/amd64 --target "$target" --build-arg "TORCH_BACKEND=$backend" \
  -f "$context/Dockerfile.rehearsal" -t "next27-bench-$target:local" "$context"
