# Maintaining om-file-format-core

Own the standalone Rust implementation. Make it safe, compatible, maintainable
and at least as fast as C on representative production reads and writes.
Use [ROADMAP.md](ROADMAP.md) for priorities. Choose the architecture and the
next useful task independently.

## Source boundary

Work directly in this checkout. Use its sources, approved fixtures and
measurements. Do not obtain or consult other compression implementations.
Keep production data outside Git. Run comparisons with C, compiled ABI tests
and consumer checks in the separate integration workspace. Use observable
failures and measurements to guide changes here.

## Engineering principles

- Preserve valid files, defined encoded bytes, consumed lengths, pointer
  advancement, ABI layouts and public contracts. Investigate discrepancies.
  Keep padding exceptions exact and preserve floating-point bit patterns.
- Use stable Rust with no production dependencies. Check sizes, offsets and
  allocations. Use wrapping arithmetic where the format requires it. Safe
  APIs must handle exact buffers and malformed input without hidden padding,
  panics or invalid access. Preserve partial-output semantics on error.
- Prefer safe code and clear encoder/decoder pairs. Document unsafe invariants,
  initialize and align scratch, and keep concurrent calls independent.
- Prefer simple loops when competitive. Retain SIMD where the gain matters.
  Keep a portable fallback, x86-64 SSE2 baseline, runtime selection of optional
  ISA features outside stream loops, AArch64 support and WASM SIMD128.

## Working independently

Measure complete operations first. Profile a real bottleneck, implement a
focused change, check correctness and compare with the same local baseline.
Confirm material changes in reverse order. Differences under about 3% rarely
merit extra work. Consider frequency, complexity and safety when deciding.
This guideline applies to timings only. Never weaken correctness tests.

Use focused tests while iterating. At substantial checkpoints run cargo test
--frozen, repeat with --features force-scalar, run cargo clippy --frozen
--all-targets and cargo fmt --check. Use Miri and fuzzing for relevant risks.

Commit verified changes locally and explain consequential decisions in Git.
Keep ROADMAP.md brief. See `omfiles-benchmarks/RUST.md` in the integration
workspace for production workloads and comparison procedures.
Put experiment results and migration history in commit messages.
Continue productive work when a check is blocked.
Preserve unrelated work. No external pushes, publishing, deployment, licensing
changes, CI work or public contract changes without explicit authorization.
