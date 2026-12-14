#!/usr/bin/env bash
set -euo pipefail
export CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUNNER=node
export RUSTFLAGS="-C target-feature=+simd128 -C link-arg=-sENVIRONMENT=node -C link-arg=-sALLOW_MEMORY_GROWTH=1 -C link-arg=-sSTACK_SIZE=5MB"
# The single-threaded Emscripten runtime cannot spawn native threads.
cargo test --frozen --release --target wasm32-unknown-emscripten --lib --tests -- \
  --skip independent_concurrent_state --skip concurrent_full_and_partial_fpx_reads \
  --skip independent_traversals_share_a_plan_and_preserve_fpx_bits
