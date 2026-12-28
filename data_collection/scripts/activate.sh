#!/usr/bin/env bash
# Source this in each Bash terminal used for collection.
source "$(conda info --base)/etc/profile.d/conda.sh" || return 1
conda activate softskill || return 1
source "$(dirname "${BASH_SOURCE[0]}")/ros_env.sh"
