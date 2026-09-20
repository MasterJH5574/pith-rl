#!/bin/bash
# Build the environment for slime with the PithTrain backend. PithTrain comes from its own uv lock,
# and slime adds only the dependencies that install against any torch.

set -euo pipefail

SLIME_DIR=$HOME/pith-rl; PITHTRAIN_DIR=$HOME/pith-train; VENV=$SLIME_DIR/.venv
export VIRTUAL_ENV=$VENV

# pithtrain and its locked dependencies. --directory reads the lock from the pith-train checkout,
# --active installs into VENV instead of creating pith-train/.venv, and --locked fails on a stale
# lock rather than resolving to something else. This step prunes, so it runs before slime.
uv venv $VENV --python 3.12
uv sync --directory $PITHTRAIN_DIR --locked --active

# slime dependencies, then slime itself. --no-deps suppresses the full requirements.txt union that
# slime declares, which would pull back everything requirements-pithtrain.txt leaves out.
uv pip install -r $SLIME_DIR/requirements-pithtrain.txt
uv pip install -e $SLIME_DIR --no-deps
