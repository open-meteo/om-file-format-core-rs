#!/usr/bin/env bash
# Link the C caller against the published layout on each native architecture.
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
case $(uname -s) in
  Linux)
    unzip -q target/dist/OmFileFormatCore.artifactbundle.zip -d "$work"
    cd "$work/OmFileFormatC.artifactbundle"
    triple=$(rustc -vV | awk '/^host:/ {print $2}')
    variant=$(jq -ce --arg t "$triple" '.artifacts.OmFileFormatC.variants[] |
      select(.supportedTriples | index($t))' info.json)
    lib=$(jq -er '.path' <<<"$variant")
    headers=$(jq -er '.staticLibraryMetadata.headerPaths[0]' <<<"$variant")
    test -f "$(jq -er '.staticLibraryMetadata.moduleMapPath' <<<"$variant")"
    ;;
  Darwin)
    unzip -q target/dist/OmFileFormatCore.xcframework.zip -d "$work"
    cd "$work/OmFileFormatC.xcframework"
    prefix=AvailableLibraries.0
    dir=$(plutil -extract "$prefix.LibraryIdentifier" raw Info.plist)
    headers=$dir/$(plutil -extract "$prefix.HeadersPath" raw Info.plist)
    lib=$dir/$(plutil -extract "$prefix.LibraryPath" raw Info.plist)
    ;;
  *) exit 1 ;;
esac
cmp "$headers/module.modulemap" "$OLDPWD/include/module.modulemap"
cmp "$headers/om_file_format.h" "$OLDPWD/include/om_file_format.h"
cc -std=c11 -Wall -Werror -I"$headers" "$OLDPWD/ci/abi.c" "$lib" -ldl -lm -lpthread -o "$work/abi"
"$work/abi"
