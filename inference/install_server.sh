#!/usr/bin/env bash
# Keep JAX and the ROS 2 interpreter in separate environments.
set -eo pipefail
cd "$(dirname "$0")/.."
if (( $# > 1 )) || [[ "${1:-cuda12}" != cuda12 ]]; then
    echo "Usage: bash inference/install_server.sh" >&2
    exit 2
fi
if [[ ! -x inference/.venv/bin/python ]]; then
    uv venv --python 3.11 inference/.venv
fi
uv pip install --python inference/.venv/bin/python -r inference/requirements-server.txt
tokenizer="$HOME/.cache/openpi/big_vision/paligemma_tokenizer.model"
if [[ ! -s "$tokenizer" ]]; then
    mkdir -p "$(dirname "$tokenizer")"
    temp=$(mktemp "$tokenizer.XXXXXX")
    trap 'rm -f "$temp"' EXIT
    curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model -o "$temp"
    mv "$temp" "$tokenizer"
fi
