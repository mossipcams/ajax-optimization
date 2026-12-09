#!/usr/bin/env bash

set -euo pipefail

MODEL="${1:-}"
TAG="${2:-model-v1}"
DRY_RUN=0
[ "${2:-}" = "--dry-run" ] && { TAG="model-v1"; DRY_RUN=1; }
[ "${3:-}" = "--dry-run" ] && DRY_RUN=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAYSO_ROOT="$REPO_ROOT/vendor/SaySo"
CONST="$SAYSO_ROOT/custom_components/sayso/const.py"

if [ -z "$MODEL" ]; then
  awk 'NR==1 {next} /^#/ {sub(/^# ?/, ""); print; next} {exit}' "${BASH_SOURCE[0]}"
  exit 2
fi

if [ ! -f "$MODEL" ]; then
  echo "error: no such file: $MODEL" >&2
  exit 1
fi

if [ "$(head -c 4 "$MODEL")" != "GGUF" ]; then
  echo "error: $MODEL is not a GGUF file (bad magic bytes)" >&2
  exit 1
fi

FILENAME="$(basename "$MODEL")"
SIZE_MB=$(( $(wc -c < "$MODEL") / 1000000 ))
echo "==> model:  $FILENAME (${SIZE_MB} MB)"

echo "==> hashing"
if command -v sha256sum >/dev/null; then
  SHA="$(sha256sum "$MODEL" | cut -d' ' -f1)"
else
  SHA="$(shasum -a 256 "$MODEL" | cut -d' ' -f1)"
fi
echo "    sha256: $SHA"

PROMOTED="${PROMOTED_MODEL:-$REPO_ROOT/training/runs/promotion/promoted_model.json}"
PROMOTED_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("gguf_sha256") or "")' "$PROMOTED" 2>/dev/null || true)"
if [ "$PROMOTED_SHA" != "$SHA" ]; then
  echo "error: $FILENAME is not the promoted model (${PROMOTED_SHA:-no gguf_sha256 in $PROMOTED})" >&2
  echo "       run ./sayso eval and ./sayso promote-model for it, or set PROMOTED_MODEL" >&2
  exit 1
fi
echo "    matches promoted model record: $PROMOTED"

SLUG="mossipcams/SaySo"
URL="https://github.com/$SLUG/releases/download/$TAG/$FILENAME"
echo "==> target: $URL"

if [ "$DRY_RUN" = "1" ]; then
  echo "==> dry run: no upload, no edit"
else
  if gh release view "$TAG" --repo "$SLUG" >/dev/null 2>&1; then
    echo "==> release $TAG exists, uploading asset"
  else
    echo "==> creating release $TAG"
    gh release create "$TAG" --repo "$SLUG" \
      --title "${TITLE:-SaySo model ${TAG#model-}}" \
      --notes "${NOTES:-GGUF weights for the SaySo conversation agent. Downloaded automatically on first setup.}" \
      --latest=false
  fi
  gh release upload "$TAG" --repo "$SLUG" "$MODEL" --clobber
fi

echo "==> repointing $CONST"
python3 - "$CONST" "$URL" "$FILENAME" "$SHA" "$DRY_RUN" <<'PY'
import re, sys

const_path, url, filename, sha, dry = sys.argv[1:6]
source = original = open(const_path).read()

wrapped = '(\n    "%s"\n    "%s"\n)' % (url[: url.rindex("/") + 1], url[url.rindex("/") + 1 :])
edits = [
    (r'DEFAULT_MODEL_URL = \((?:\s*"[^"]*"\s*)+\)|DEFAULT_MODEL_URL = "[^"]*"',
     f"DEFAULT_MODEL_URL = {wrapped}"),
    (r'DEFAULT_MODEL_FILENAME = "[^"]*"',
     f'DEFAULT_MODEL_FILENAME = "{filename}"'),
    (r'DEFAULT_MODEL_SHA256: str \| None = (?:None|"[^"]*"|\(\s*"[^"]*"\s*\))',
     f'DEFAULT_MODEL_SHA256: str | None = (\n    "{sha}"\n)'),
]
for pattern, replacement in edits:
    source, count = re.subn(pattern, replacement, source, count=1)
    if count != 1:
        sys.exit(f"error: could not rewrite {pattern.split(' ')[0]} in {const_path}")

if dry == "1":
    print("    (dry run) would write:")
    for line in source.splitlines():
        if "DEFAULT_MODEL_" in line or sha in line or line.strip().startswith('"https://github.com'):
            print("      " + line)
else:
    open(const_path, "w").write(source)
    print("    updated DEFAULT_MODEL_URL, DEFAULT_MODEL_FILENAME, DEFAULT_MODEL_SHA256")
PY

echo
if [ "$DRY_RUN" = "1" ]; then
  echo "Dry run complete. Re-run without --dry-run to publish."
else
  echo "Done. Review and commit:"
  echo "    git -C \"$SAYSO_ROOT\" diff custom_components/sayso/const.py"
fi
