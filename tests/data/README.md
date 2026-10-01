# C compatibility vectors

`c-compat.txt` contains 242 synthetic cases captured from the existing OM C
implementation on little-endian x86-64 (`clang -O1 -march=x86-64-v3`). It contains
data only; tests require no C compiler, Python, network, or parent repository.

Coverage: 60 initial-value encodings, 50 variable-byte encodings, 41 packing
cases, 60 VP4 streams and 31 FPX streams. These include all four integer types,
supported layouts, VP4 transforms and exception forms, FPX special bit patterns,
nonzero predictors, mixed representations, and partial/multiple-block boundaries.
The other crate tests exhaust packing widths and provide broader roundtrip coverage.

Each pipe-separated row names its original capture and stores operation parameters,
input words, original C bytes and exact unused-bit locations. Hex words are
little-endian; `-` means empty. Padding entries are `byte-offset:hex-mask`.
Rust must emit zero at those bits and match every other bit exactly.

Seven rows mark known C self-decoder failures (`C-self-roundtrip=0`), including
the narrow u64 vertical lane mismatch and affected VP4/FPX streams. They remain
mandatory Rust decode/encode tests against the original input, not C's incorrect
decoded values. All rows are also checked for Rust roundtrips, consumed lengths,
truncation failures, short output and buffer canaries.

This frozen corpus guards wire compatibility; it does not execute C or certify
all architectures. Live reverse C comparisons remain an external developer check.
