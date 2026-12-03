#!/usr/bin/env bash
set -euo pipefail
# Profile-Guided Optimization (PGO) build helper for ElementaRL v0.17.0
# Requires: cargo install cargo-pgo && rustup component add llvm-tools-preview
echo "[1/3] Building PGO-instrumented release binary..."
cargo pgo build -- --release
echo "[2/3] Collecting profile data via Balance Benchmark..."
./target/x86_64-unknown-linux-gnu/release/elementa-rl --load models/ benchmark --games 8 || \
  ./target/release/elementa-rl --load models/ benchmark --games 8
echo "[3/3] Rebuilding PGO-optimized release binary..."
cargo pgo optimize build -- --release
echo "Done! PGO-optimized ElementaRL binary is ready."
