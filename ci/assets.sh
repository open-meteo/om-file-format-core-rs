#!/usr/bin/env bash
# Assemble the two tested archives without rebuilding either library.
set -euo pipefail
version=$(cargo metadata --frozen --no-deps --format-version 1 | jq -er '.packages[0].version')
cd target/dist
base=https://github.com/open-meteo/om-file-format-core-rs/releases/download/$version
for kind in xcframework artifactbundle; do
  zip=OmFileFormatCore.$kind.zip
  unzip -tq "$zip"
  if [[ $kind == artifactbundle ]]; then
    unzip -p "$zip" OmFileFormatC.artifactbundle/info.json |
      jq -e --arg v "$version" '.artifacts.OmFileFormatC.version == $v' >/dev/null
  else
    unzip -p "$zip" OmFileFormatC.xcframework/Info.plist >/dev/null
  fi
done
sha256sum OmFileFormatCore.{xcframework,artifactbundle}.zip >SHA256SUMS
while read -r checksum file; do
  printf -- '- [%s](%s/%s)  \n  `%s`\n' "$file" "$base" "$file" "$checksum"
done <SHA256SUMS >checksums.md
printf "\n[Source for this release](https://github.com/open-meteo/om-file-format-core-rs/archive/refs/tags/%s.tar.gz)\n" "$version" >>checksums.md
cat checksums.md
