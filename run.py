#!/usr/bin/env python3
"""
Standalone launcher for audio-lyrics.

Run it with any system Python 3.9+ and it handles the rest — creating the
virtualenv and installing dependencies on first use, then handing off to the
transcriber:

    python3 run.py song.mp3
    python3 run.py song.mp3 --model large-v3 --language en
    python3 run.py --setup            # just build the environment, don't transcribe

Every other flag is passed straight through to scripts/transcribe.py, so
`python3 run.py --help` shows the full option list.

This exists so the tool is usable without Claude Code, without activating a
venv, and without knowing where anything lives.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
TRANSCRIBE = ROOT / "scripts" / "transcribe.py"

# Kept in sync with requirements.txt / setup.sh.
CORE_DEPS = ["faster-whisper"]
MIN_PYTHON = (3, 9)


def venv_python() -> Path:
    """Interpreter inside the venv (Windows puts it in Scripts/)."""
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def have_backend(py: Path) -> bool:
    if not py.exists():
        return False
    probe = subprocess.run(
        [str(py), "-c", "import faster_whisper"],
        capture_output=True,
    )
    return probe.returncode == 0


def bootstrap() -> Path:
    """Create the venv and install dependencies. Returns the venv interpreter."""
    py = venv_python()

    if not py.exists():
        print(f">> creating virtualenv at {VENV}", file=sys.stderr)
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
        py = venv_python()

    print(">> installing dependencies (first run only, this takes a few minutes)",
          file=sys.stderr)
    # Long timeout and retries: the ML wheels are hundreds of MB and the pip
    # default of 15s drops them on a slow connection.
    pip = [str(py), "-m", "pip", "install", "--timeout", "120", "--retries", "5"]
    # pip writes to stdout; send it to stderr so --json-summary stays pipeable
    # even on the very first run.
    subprocess.run(pip + ["--quiet", "--upgrade", "pip"], check=True, stdout=sys.stderr)
    subprocess.run(pip + CORE_DEPS, check=True, stdout=sys.stderr)

    # Apple Silicon gets a faster native backend when the wheel is available.
    # Never fatal — faster-whisper already works at this point.
    if sys.platform == "darwin" and os.uname().machine == "arm64":
        print(">> trying mlx-whisper (Apple Silicon, optional)", file=sys.stderr)
        subprocess.run(pip + ["--quiet", "mlx-whisper"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(">> environment ready", file=sys.stderr)
    return py


def main() -> int:
    if sys.version_info < MIN_PYTHON:
        sys.exit(f"ERROR: Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ required, "
                 f"found {sys.version.split()[0]}")

    if not TRANSCRIBE.exists():
        sys.exit(f"ERROR: cannot find {TRANSCRIBE}. Run this from a full checkout.")

    if not shutil.which("ffmpeg"):
        sys.exit(
            "ERROR: ffmpeg not found on PATH.\n"
            "  macOS:   brew install ffmpeg\n"
            "  Ubuntu:  sudo apt install ffmpeg\n"
            "  Windows: winget install Gyan.FFmpeg"
        )

    args = sys.argv[1:]
    setup_only = "--setup" in args
    if setup_only:
        args.remove("--setup")

    py = venv_python()
    if not have_backend(py):
        py = bootstrap()

    if setup_only:
        print(f"OK. venv python: {py}")
        return 0

    if not args:
        print(__doc__.strip(), file=sys.stderr)
        return 2

    # Hand off. The child inherits stdio, so progress and JSON output behave
    # exactly as they would when calling transcribe.py directly.
    return subprocess.run([str(py), str(TRANSCRIBE), *args]).returncode


if __name__ == "__main__":
    sys.exit(main())
