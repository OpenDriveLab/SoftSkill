#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
if (( $# > 1 )) || [[ "${1:-cuda12}" != cuda12 ]]; then
    echo "Usage: bash training/install.sh" >&2
    exit 2
fi
if [[ ! -x training/.venv/bin/python ]]; then
    uv venv --python 3.11 training/.venv
fi
uv pip install --python training/.venv/bin/python -r training/requirements.txt
