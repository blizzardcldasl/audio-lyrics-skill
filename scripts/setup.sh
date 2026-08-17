#!/usr/bin/env bash
# Create the audio-lyrics venv and install the transcription stack.
# Idempotent: safe to re-run. Prints the venv python path on success.
set -euo pipefail

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$SKILL_DIR/.venv"
PY="$VENV/bin/python"

WITH_SEPARATION=0
for arg in "$@"; do
  case "$arg" in
    --with-separation) WITH_SEPARATION=1 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ERROR: ffmpeg not found. Install it first:  brew install ffmpeg" >&2
  exit 1
fi

if [ ! -x "$PY" ]; then
  echo ">> creating venv at $VENV"
  python3 -m venv "$VENV"
fi

# Model wheels are large; the default 15s socket timeout drops them on slow links.
PIP=("$PY" -m pip install --timeout 120 --retries 5)

"${PIP[@]}" --quiet --upgrade pip

echo ">> installing faster-whisper (primary backend)"
"${PIP[@]}" faster-whisper

# mlx-whisper is Apple-Silicon-native and noticeably faster on M-series.
# Best effort only: never fail setup if the wheel is unavailable for this Python.
if [ "$(uname -m)" = "arm64" ] && [ "$(uname -s)" = "Darwin" ]; then
  echo ">> attempting mlx-whisper (Apple Silicon accelerator, optional)"
  "${PIP[@]}" mlx-whisper 2>/dev/null && echo "   mlx-whisper installed" || echo "   mlx-whisper unavailable, skipping (faster-whisper will be used)"
fi

if [ "$WITH_SEPARATION" = "1" ]; then
  echo ">> installing demucs for vocal separation (large: pulls torch)"
  "${PIP[@]}" demucs 2>/dev/null && echo "   demucs installed" || {
    echo "   demucs install FAILED (common on newer Python versions)." >&2
    echo "   Transcription still works; --separate will be unavailable." >&2
  }
fi

echo
echo "OK. venv python: $PY"
"$PY" - <<'EOF'
mods = []
for name in ("faster_whisper", "mlx_whisper", "demucs"):
    try:
        __import__(name)
        mods.append(name)
    except Exception:
        pass
print("available backends/tools:", ", ".join(mods) or "none")
EOF
