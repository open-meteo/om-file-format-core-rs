# Changelog

## [0.1.1-alpha.1](https://github.com/open-meteo/om-file-format-core-rs/compare/0.1.0-alpha.1...0.1.1-alpha.1) (2026-12-22)


### Performance Improvements

* compact 32-bit VP4 exceptions in registers on AVX-512 ([#40](https://github.com/open-meteo/om-file-format-core-rs/issues/40)) ([9cacc84](https://github.com/open-meteo/om-file-format-core-rs/commit/9cacc8445d078cc6ce8981f9bfded84f7517b12c))
* compact VP4 exceptions in registers before storing on AVX-512 ([#39](https://github.com/open-meteo/om-file-format-core-rs/issues/39)) ([1cd87a1](https://github.com/open-meteo/om-file-format-core-rs/commit/1cd87a169e41d079591a979a6843f92a1c08f050))
* fill empty VP4 bitmap groups with the running predictor ([#42](https://github.com/open-meteo/om-file-format-core-rs/issues/42)) ([65480e5](https://github.com/open-meteo/om-file-format-core-rs/commit/65480e5e0ffb9e4be133d1dabaf1b46084c0783a))

## [0.1.0-alpha.1](https://github.com/open-meteo/om-file-format-core-rs/compare/0.1.0-alpha...0.1.0-alpha.1) (2026-12-21)


### Features

* make C ABI exports optional ([#5](https://github.com/open-meteo/om-file-format-core-rs/issues/5)) ([dbcdd23](https://github.com/open-meteo/om-file-format-core-rs/commit/dbcdd23f477f21628c198968be4afe758023fbc6))
* reuse owned variable metadata buffers ([#6](https://github.com/open-meteo/om-file-format-core-rs/issues/6)) ([fdf8670](https://github.com/open-meteo/om-file-format-core-rs/commit/fdf8670c60c31132ab838a804d635c892deec9ae))


### Bug Fixes

* size decoder scratch according to the encoded element width ([#11](https://github.com/open-meteo/om-file-format-core-rs/issues/11)) ([828ce34](https://github.com/open-meteo/om-file-format-core-rs/commit/828ce340b91e530c19518af32b106b74670871c2))


### Performance Improvements

* accelerate VP4 u16 bitmap decoding and exception splitting ([#22](https://github.com/open-meteo/om-file-format-core-rs/issues/22)) ([fd35b9d](https://github.com/open-meteo/om-file-format-core-rs/commit/fd35b9d49183c34304e15a162c53f5c9c5b57432))
* decode complete chunk indexes directly into the destination ([#18](https://github.com/open-meteo/om-file-format-core-rs/issues/18)) ([ca82e94](https://github.com/open-meteo/om-file-format-core-rs/commit/ca82e94b50e76646768ce4f5bc5dc0cee0f94883))
* enable WASM kernels by SIMD128 capability ([3c5e399](https://github.com/open-meteo/om-file-format-core-rs/commit/3c5e3997e8e75e25e9057aa1b7e3f6244beeca66))
* expand and reconstruct 32 VP4 bitmap values per AVX-512 group ([#28](https://github.com/open-meteo/om-file-format-core-rs/issues/28)) ([5f62d22](https://github.com/open-meteo/om-file-format-core-rs/commit/5f62d22ac01d6c2532bb609bcd514df7201b46d7))
* extend WASM SIMD128 decoding to wider VP4 u16 bitmap blocks ([#37](https://github.com/open-meteo/om-file-format-core-rs/issues/37)) ([8eca781](https://github.com/open-meteo/om-file-format-core-rs/commit/8eca781a9ba9d2dffac019e1590538f7c792dc73))
* fuse VP4 bitmap expansion and Zigzag reconstruction on AVX2 ([#30](https://github.com/open-meteo/om-file-format-core-rs/issues/30)) ([e20264b](https://github.com/open-meteo/om-file-format-core-rs/commit/e20264b898e5f2ada0fb336911fe7a132c83035d))
* optimize Delta2D and XOR filters with vertical strip reconstruction ([#34](https://github.com/open-meteo/om-file-format-core-rs/issues/34)) ([48890ab](https://github.com/open-meteo/om-file-format-core-rs/commit/48890ab251ceb88a8c5f14e70f6894bc6fd5cab0))
* reconstruct horizontal u64 deltas while unpacking ([#14](https://github.com/open-meteo/om-file-format-core-rs/issues/14)) ([ee6d858](https://github.com/open-meteo/om-file-format-core-rs/commit/ee6d8589fc6727c73198afca4a9bf157bb9d8e8c))
* reuse fused bitmap decoding for 127-value VP4 tails ([#24](https://github.com/open-meteo/om-file-format-core-rs/issues/24)) ([ba08c2a](https://github.com/open-meteo/om-file-format-core-rs/commit/ba08c2ac8205480a6e5afcebb4083c2b7881a0ef))
* vectorize VP4 width counts for full u16 blocks up to eight bits ([#27](https://github.com/open-meteo/om-file-format-core-rs/issues/27)) ([49c1819](https://github.com/open-meteo/om-file-format-core-rs/commit/49c181920915b8b17e6c856a85c14bdff49600a0))


### Miscellaneous Chores

* prepare 0.1.0-alpha.1 ([b05c28c](https://github.com/open-meteo/om-file-format-core-rs/commit/b05c28ce44772539eddc905bec758026afa8d3a7))

## 0.1.0-alpha (2026-12-14)


### Bug Fixes

* align native and ABI request planning for empty V3 chunks ([d214b76](https://github.com/open-meteo/om-file-format-core-rs/commit/d214b76c152090f832347b8c6f4c4fe7949d8881))


### Continuous Integration

* prepare the first Rust core prerelease ([ffbb944](https://github.com/open-meteo/om-file-format-core-rs/commit/ffbb94438661f6840569743016b8458f58e7863b))
