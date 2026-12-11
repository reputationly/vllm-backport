#!/bin/bash
# Build (and optionally push) the ERNIE-5.5 SM80 image from this repository.
# usage: build.sh <tag> [--push]     run on an arm64 host that has the base image
set -euo pipefail
TAG="${1:?tag}"; PUSH="${2:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"; P="$HERE/payload"
bash "$HERE/stage_payload.sh"
docker build --provenance=false --sbom=false -t "$TAG" "$HERE"
docker run --rm --gpus all --entrypoint python3 "$TAG" -c \
  "import vllm.plugins as p; p.load_general_plugins(); \
from vllm.v1.attention.ops import triton_mla_sparse_kernel as k; import inspect; \
assert 'sinks' in inspect.signature(k.triton_mla_sparse_attention).parameters; \
print('plugin + sink kernel ok')"
rm -rf "$P"
[ "$PUSH" = "--push" ] && docker push "$TAG"
docker inspect "$TAG" --format 'image {{.Id}}'
