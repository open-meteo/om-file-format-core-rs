#!/usr/bin/env bash
# Only a draft pointing at the exact tested commit may receive assets.
set -euo pipefail
version=$(jq -r '.["."] // empty' .release-please-manifest.json)
if [[ $CREATED_TAG != "$version" ]]; then
  echo "Release tag does not match the manifest" >&2
  exit 1
fi
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]] || {
  echo "Expected a bare release or prerelease version" >&2
  exit 1
}
[[ $UPLOAD_URL =~ /releases/([0-9]+)/assets ]] || { echo "Missing release ID" >&2; exit 1; }
draft=${BASH_REMATCH[1]}
[[ $(cargo metadata --frozen --no-deps --format-version 1 | jq -r '.packages[0].version') == "$version" ]]
cd target/dist
sha256sum -c SHA256SUMS
# Resume partial uploads only on the matching draft. Never replace published files.
api="repos/$GITHUB_REPOSITORY/releases/$draft"
read_draft() {
  gh api "$api" >draft.json
  jq -e --arg sha "$GITHUB_SHA" --arg tag "$version" \
    '.draft and .target_commitish == $sha and .tag_name == $tag
     and .prerelease == ($tag | contains("-"))' draft.json >/dev/null || {
      echo "Draft commit, tag or prerelease status does not match" >&2
      exit 1
    }
}
read_draft
files=(OmFileFormatCore.{xcframework,artifactbundle}.zip SHA256SUMS)
for file in "${files[@]}"; do
  asset=$(jq -c --arg file "$file" '.assets[] | select(.name == $file)' draft.json)
  if [[ -n $asset ]]; then
    if jq -e '.state == "uploaded"' <<<"$asset" >/dev/null; then
      continue
    fi
    # GitHub can leave an empty starter after an interrupted upload.
    id=$(jq -er 'select(.state == "starter" and .size == 0) | .id' <<<"$asset")
    gh api --method DELETE "repos/$GITHUB_REPOSITORY/releases/assets/$id"
  fi
  curl -fsS -H "Authorization: Bearer $GH_TOKEN" \
    -H "Content-Type: application/octet-stream" --data-binary "@$file" \
    "https://uploads.github.com/$api/assets?name=$file" >/dev/null
done
read_draft
for file in "${files[@]}"; do
  digest=$(sha256sum "$file" | cut -d' ' -f1)
  jq -e --arg file "$file" --arg digest "sha256:$digest" \
    'any(.assets[]; .name == $file and .state == "uploaded" and .digest == $digest)' draft.json >/dev/null || {
      echo "Missing upload or SHA-256 mismatch for $file" >&2
      exit 1
    }
done
jq --rawfile sums checksums.md \
  '{draft: false, body: (.body + "\n\n### SwiftPM archives and SHA-256 checksums\n\n" + $sums)}' \
  draft.json | gh api --method PATCH "$api" --input - >/dev/null
