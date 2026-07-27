#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${repo_root}/target}"
results_dir="${CARGO_TARGET_DIR}/benchmarks"

if ! command -v taskset >/dev/null 2>&1; then
  echo "error: taskset is required to pin the benchmark" >&2
  exit 1
fi

if [[ -z "${OM_BENCH_CORE:-}" ]]; then
  affinity="$(taskset -pc $$ | cut -d: -f2 | tr -d ' ')"
  first_group="${affinity%%,*}"
  OM_BENCH_CORE="${first_group%%-*}"
fi

export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"
export OM_BENCH_SAMPLES="${OM_BENCH_SAMPLES:-7}"
export OM_BENCH_SAMPLE_MS="${OM_BENCH_SAMPLE_MS:-20}"

mkdir -p "${results_dir}"
cd "${repo_root}"
cargo bench --locked --features benchmark-support --bench native_bench --no-run

benchmark="$(
  find "${CARGO_TARGET_DIR}/release/deps" -maxdepth 1 -type f -perm -u+x \
    -name 'native_bench-*' -printf '%T@ %p\n' |
    sort -nr |
    head -n1 |
    cut -d' ' -f2-
)"
if [[ -z "${benchmark}" ]]; then
  echo "error: native benchmark executable was not produced" >&2
  exit 1
fi

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
output="${results_dir}/native-${timestamp}.txt"
echo "Pinned core: ${OM_BENCH_CORE}"
echo "Rust flags: ${RUSTFLAGS}"
echo "Results: ${output}"

taskset -c "${OM_BENCH_CORE}" "${benchmark}" 2>&1 | tee "${output}"

grep -q '^CONFIG ' "${output}"
grep -q '^RESULT ' "${output}"
grep -q '^SUMMARY ' "${output}"
if [[ -z "${OM_BENCH_FILTER:-}" ]]; then
  result_count="$(grep -c '^RESULT ' "${output}")"
  if [[ "${result_count}" != "241" ]]; then
    echo "error: expected 241 standalone workloads, found ${result_count}" >&2
    exit 1
  fi
fi
