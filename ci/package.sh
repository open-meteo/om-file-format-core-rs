#!/usr/bin/env bash
# Run from the crate root on Linux or macOS with both Rust targets installed.
set -euo pipefail
export CARGO_TARGET_DIR="$PWD/target"
out="$PWD/target/dist"
mkdir -p "$out"
stage=$(mktemp -d "$PWD/target/package.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
case $(uname -s) in
  Linux) platform=unknown-linux-gnu; kind=artifactbundle ;;
  Darwin) platform=apple-darwin; kind=xcframework ;;
  *) exit 1 ;;
esac

libs=()
for arch in x86_64 aarch64; do
  triple=$arch-$platform
  # Override host-specific flags. Optional SIMD is selected at runtime.
  unset CARGO_ENCODED_RUSTFLAGS
  export RUSTFLAGS=''
  if [[ $arch == x86_64 ]]; then export RUSTFLAGS='-C target-cpu=x86-64'; fi
  cargo build --release --frozen --lib --target "$triple"
  libs+=("$CARGO_TARGET_DIR/$triple/release/libom_file_format_core.a")
done

bundle=OmFileFormatC.$kind
if [[ $kind == xcframework ]]; then
  lib=$stage/libom_file_format_core.a
  lipo -create "${libs[@]}" -output "$lib"
  lipo "$lib" -verify_arch arm64 x86_64
  xcodebuild -create-xcframework -library "$lib" -headers "$PWD/include" -output "$stage/$bundle"
else
  version=$(cargo metadata --no-deps --frozen --format-version 1 | jq -r '.packages[0].version')
  mkdir "$stage/$bundle"
  cp -R include "$stage/$bundle/"
  for lib in "${libs[@]}"; do
    triple=$(basename "$(dirname "$(dirname "$lib")")")
    mkdir "$stage/$bundle/$triple"
    cp "$lib" "$stage/$bundle/$triple/"
  done
  jq -n --arg version "$version" '{
    schemaVersion: "1.0",
    artifacts: {OmFileFormatC: {type: "staticLibrary", version: $version,
      variants: (["x86_64-unknown-linux-gnu","aarch64-unknown-linux-gnu"] | map({
        path: (. + "/libom_file_format_core.a"), supportedTriples: [.],
        staticLibraryMetadata: {headerPaths: ["include"], moduleMapPath: "include/module.modulemap"}
      }))
    }}
  }' >"$stage/$bundle/info.json"
fi

cp LICENSE "$stage/$bundle/"
archive=OmFileFormatCore.$kind.zip
cd "$stage"
# Keep zip metadata stable across rebuilds of identical libraries.
export TZ=UTC
find "$bundle" -exec touch -t 200001010000 {} +
find "$bundle" -type f | LC_ALL=C sort | zip -q -X "$archive" -@
unzip -tq "$archive"
mv "$archive" "$out/"
cd "$out"
shasum -a 256 "$archive"
