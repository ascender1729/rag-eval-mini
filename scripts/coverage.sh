#!/usr/bin/env bash
# Coverage for both layers. Rust: cargo-llvm-cov (needs llvm-tools; set LLVM_COV and
# LLVM_PROFDATA if the rustup component is not installed). Python: coverage.py.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo llvm-cov --summary-only
python -m coverage run -m pytest -q
python -m coverage report
