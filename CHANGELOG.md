# Changelog

## [0.2.0-alpha](https://github.com/open-meteo/om-file-format-core-rs/compare/0.1.0-alpha...0.2.0-alpha) (2026-12-19)


### Features

* make C ABI exports optional ([#5](https://github.com/open-meteo/om-file-format-core-rs/issues/5)) ([dbcdd23](https://github.com/open-meteo/om-file-format-core-rs/commit/dbcdd23f477f21628c198968be4afe758023fbc6))
* reuse owned variable metadata buffers ([#6](https://github.com/open-meteo/om-file-format-core-rs/issues/6)) ([fdf8670](https://github.com/open-meteo/om-file-format-core-rs/commit/fdf8670c60c31132ab838a804d635c892deec9ae))


### Bug Fixes

* size decoder scratch according to the encoded element width ([#11](https://github.com/open-meteo/om-file-format-core-rs/issues/11)) ([828ce34](https://github.com/open-meteo/om-file-format-core-rs/commit/828ce340b91e530c19518af32b106b74670871c2))


### Performance Improvements

* accelerate VP4 u16 bitmap decoding and exception splitting ([#22](https://github.com/open-meteo/om-file-format-core-rs/issues/22)) ([fd35b9d](https://github.com/open-meteo/om-file-format-core-rs/commit/fd35b9d49183c34304e15a162c53f5c9c5b57432))
* decode complete chunk indexes directly into the destination ([#18](https://github.com/open-meteo/om-file-format-core-rs/issues/18)) ([ca82e94](https://github.com/open-meteo/om-file-format-core-rs/commit/ca82e94b50e76646768ce4f5bc5dc0cee0f94883))
* enable WASM kernels by SIMD128 capability ([3c5e399](https://github.com/open-meteo/om-file-format-core-rs/commit/3c5e3997e8e75e25e9057aa1b7e3f6244beeca66))
* reconstruct horizontal u64 deltas while unpacking ([#14](https://github.com/open-meteo/om-file-format-core-rs/issues/14)) ([ee6d858](https://github.com/open-meteo/om-file-format-core-rs/commit/ee6d8589fc6727c73198afca4a9bf157bb9d8e8c))

## 0.1.0-alpha (2026-12-14)


### Bug Fixes

* align native and ABI request planning for empty V3 chunks ([d214b76](https://github.com/open-meteo/om-file-format-core-rs/commit/d214b76c152090f832347b8c6f4c4fe7949d8881))


### Continuous Integration

* prepare the first Rust core prerelease ([ffbb944](https://github.com/open-meteo/om-file-format-core-rs/commit/ffbb94438661f6840569743016b8458f58e7863b))
