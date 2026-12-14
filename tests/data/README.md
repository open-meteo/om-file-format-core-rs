# Wire compatibility vectors

[c-compat.txt](c-compat.txt) contains 274 synthetic cases. The first 242 were captured from
OM C on little-endian x86-64 with `clang -O1 -march=x86-64-v3`. The
[standalone test](../c_compat.rs) reads these vectors without a C toolchain.

Each pipe-separated row records the operation, parameters, input words,
wire bytes and unused bits. Hex words are little-endian. A dash means
empty. Padding entries use `byte-offset:hex-mask`. The Rust encoder must
clear those bits and match every other bit exactly.

The narrow u64, VP4 and FPX64 vectors use the corrected lane order from
OM C c184ec6 (Clang -O1 -march=native on x86-64). All rows roundtrip.
Tests check consumed lengths, truncation, short output and buffer canaries.

The 32 `om/` vectors come from the frozen Swift fixtures in
`open-meteo/om-file-format` at c184ec6. They cover block and width
transitions, exceptions, wraparound and IEEE bit patterns. The four
`-padding` streams retain historical bytes. Their masks record the bits
that differ from the corresponding canonical fixtures.
