#!/usr/bin/env bash
set -euo pipefail
# Cargo reuses the same portable executables for every runner.
export RUSTFLAGS="-C target-cpu=x86-64"
for cpu in qemu64,-sse3,-ssse3 Conroe Haswell-v4 native; do
  echo "Testing $cpu"
  if [[ $cpu == native ]]; then
    unset CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER
  else
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="qemu-x86_64 -cpu $cpu"
  fi
  cargo test --release --frozen --target x86_64-unknown-linux-gnu \
    --lib --test c_compat --test wide64 --test file_roundtrip -- --test-threads=1
done
