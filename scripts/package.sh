#!/usr/bin/env bash
# Build a distributable audio-lyrics.zip for upload to claude.ai / Claude Desktop
# (Settings > Features > Skills). Excludes the venv, caches, and any local output.
set -euo pipefail

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="audio-lyrics"
DIST="$SKILL_DIR/dist"
STAGE="$DIST/$NAME"

rm -rf "$STAGE" "$DIST/$NAME.zip"
mkdir -p "$STAGE/scripts" "$STAGE/references"

# The zip must contain a single top-level folder whose SKILL.md sits at its root.
cp "$SKILL_DIR/SKILL.md" "$STAGE/"
cp "$SKILL_DIR/scripts/transcribe.py" "$SKILL_DIR/scripts/setup.sh" "$STAGE/scripts/"
cp "$SKILL_DIR/references/tuning.md" "$STAGE/references/"
[ -f "$SKILL_DIR/LICENSE" ] && cp "$SKILL_DIR/LICENSE" "$STAGE/"

cd "$DIST"
zip -qr "$NAME.zip" "$NAME" -x '*.DS_Store' '*__pycache__*'
rm -rf "$STAGE"

echo "built: $DIST/$NAME.zip"
unzip -l "$DIST/$NAME.zip"
