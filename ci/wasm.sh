#!/usr/bin/env bash
set -euo pipefail
export RUSTFLAGS="-C target-feature=+simd128 -C link-arg=-sENVIRONMENT=node -C link-arg=-sALLOW_MEMORY_GROWTH=1 -C link-arg=-sSTACK_SIZE=5MB"
cargo test --frozen --release --target wasm32-unknown-emscripten --lib --tests --no-run
# The container starts with an empty target directory. Keep only linked tests.
find "$CARGO_TARGET_DIR" -type f \( -name '*.js' -o -name '*.wasm' \) -exec cp -t /tests {} +
