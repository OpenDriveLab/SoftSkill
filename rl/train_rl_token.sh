#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
# Keep ROS and the collection environment's Python 3.10 packages out of Python 3.11.
unset PYTHONHOME PYTHONPATH
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"
export WANDB_MODE="${WANDB_MODE:-offline}"
exec training/.venv/bin/python -u -m rl.train_rl_token "$@"
