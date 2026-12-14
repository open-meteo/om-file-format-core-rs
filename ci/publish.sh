#!/usr/bin/env bash
# Only a draft pointing at the exact tested commit may receive assets.
set -euo pipefail
version=$(jq -r '.["."] // empty' .release-please-manifest.json)
if [[ $CREATED_TAG != "$version" ]]; then
  echo "Release tag does not match the manifest" >&2
  exit 1
fi
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
draft=$(gh api "repos/$GITHUB_REPOSITORY/releases?per_page=100" |
  jq -r --arg tag "$version" --arg sha "$GITHUB_SHA" \
    '.[] | select(.draft and .tag_name == $tag and .target_commitish == $sha) | .id')
[[ $draft =~ ^[0-9]+$ ]] || { echo "Expected one matching release draft" >&2; exit 1; }
[[ $(cargo metadata --frozen --no-deps --format-version 1 | jq -r '.packages[0].version') == "$version" ]]
cd target/dist
sha256sum -c SHA256SUMS
# Resume partial uploads only on the matching draft. Never replace published files.
api="repos/$GITHUB_REPOSITORY/releases/$draft"
gh api "$api" >draft.json
for file in OmFileFormatCore.{xcframework,artifactbundle}.zip SHA256SUMS; do
  if ! jq -e --arg file "$file" 'any(.assets[]; .name == $file)' draft.json >/dev/null; then
    gh release upload "$version" "$file"
  fi
done
gh api "$api" >draft.json
jq -e --arg sha "$GITHUB_SHA" --arg tag "$version" \
  '.draft and .target_commitish == $sha and .tag_name == $tag' draft.json >/dev/null
for file in OmFileFormatCore.{xcframework,artifactbundle}.zip SHA256SUMS; do
  digest=$(sha256sum "$file" | cut -d' ' -f1)
  jq -e --arg file "$file" --arg digest "sha256:$digest" \
    'any(.assets[]; .name == $file and .state == "uploaded" and .digest == $digest)' draft.json >/dev/null
done
jq --rawfile sums checksums.md \
  '{draft: false, body: (.body + "\n\n### SwiftPM archives and SHA-256 checksums\n\n" + $sums)}' \
  draft.json | gh api --method PATCH "$api" --input - >/dev/null
