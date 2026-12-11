set shell := ["bash", "-eu", "-o", "pipefail", "-c"]
set positional-arguments

default:
    @just --list

# Inspect the host and project tools.
doctor:
    @bash ./nm doctor

# Set up Python, CMake, Ninja, and LLVM/MLIR in the project directory.
setup:
    @/usr/bin/python3 tools/jobs.py start setup

# Build the shared model runner in tmux; repeat --model to prefetch checkpoints.
build *args:
    @/usr/bin/python3 tools/jobs.py start llm-build "$@"

# Launch the full experiment for exactly one model in tmux.
run *args:
    @/usr/bin/python3 tools/jobs.py start llm-run "$@"

# Generate with one selected model and its frozen adaptive policy.
generate *args:
    @bash ./nm llm-generate "$@"

# Capture independent BF16 PyTorch projection references for one decode token.
reference *args:
    @bash ./nm llm-reference "$@"

# Run job-control and model-selection regression tests.
test:
    @/usr/bin/python3 tests/test_jobs.py
    @source ./env.sh && "$NM_PYTHON" tests/test_llm_workflow.py

# Check native kernels and both decoder graphs using tiny generated fixtures.
test-llm directory="build/llm":
    @source ./env.sh && "$NM_PYTHON" tests/test_llm_native.py "$1"

status:
    @/usr/bin/python3 tools/jobs.py status

logs:
    @/usr/bin/python3 tools/jobs.py logs

attach:
    @/usr/bin/python3 tools/jobs.py attach

stop:
    @/usr/bin/python3 tools/jobs.py stop

jobs:
    @/usr/bin/python3 tools/jobs.py list

# Update only while the VM is idle.
pull:
    @/usr/bin/python3 tools/jobs.py guard
    git pull --ff-only
