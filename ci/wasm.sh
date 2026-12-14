#!/usr/bin/env bash
set -euo pipefail
export CARGO_INCREMENTAL=1
export RUSTFLAGS="-C target-feature=+simd128 -C link-arg=-sENVIRONMENT=node -C link-arg=-sALLOW_MEMORY_GROWTH=1 -C link-arg=-sSTACK_SIZE=5MB"
cargo test --frozen --release --target wasm32-unknown-emscripten --lib --tests --no-run
# Only the incremental directory persists between builds.
find "$CARGO_TARGET_DIR" -type f \( -name '*.js' -o -name '*.wasm' \) -exec cp -t /tests {} +
# Rust creates owner-only lock files. Let the host runner archive them.
chown -R "$(stat -c %u:%g /tests)" "$CARGO_TARGET_DIR/wasm32-unknown-emscripten/release/incremental"
