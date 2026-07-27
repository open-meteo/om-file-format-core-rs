#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${repo_root}/target}"

cd "${repo_root}"
cargo fmt --all -- --check
cargo test --locked
cargo test --locked --features conformance
cargo test --locked --features conformance,force-scalar
cargo test --locked --features conformance --release
