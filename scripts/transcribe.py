#!/usr/bin/env python3
"""
Extract lyrics from an audio file (MP3, M4A, WAV, FLAC...) using Whisper.

Tuned for *sung* audio rather than speech: sustained vowels, instrumental beds,
and heavily repeated choruses all break the defaults that work fine on podcasts.

Usage:
    python transcribe.py song.mp3
    python transcribe.py song.mp3 --formats lrc,txt,json --model large-v3
    python transcribe.py song.mp3 --separate            # isolate vocals first
    python transcribe.py *.mp3 --outdir ./lyrics

Outputs (into --outdir, default alongside the input):
    <name>.txt   plain lyric lines
    <name>.lrc   timestamped lyrics for music players
    <name>.srt   subtitles
    <name>.json  full data incl. word-level timings and confidence
    <name>.md    review sheet with low-confidence lines flagged
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path

# Whisper is trained on speech; without a nudge it tends to punctuate lyrics as
# prose. This prompt biases it toward short, line-per-phrase output.
LYRIC_PROMPT = (
    "The following is the transcription of a song's lyrics, "
    "written one short line per phrase."
)

AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".flac", ".aac", ".ogg", ".opus", ".wma", ".aiff", ".mp4", ".mov"}

MLX_MODELS = {
    "tiny": "mlx-community/whisper-tiny",
    "base": "mlx-community/whisper-base",
    "small": "mlx-community/whisper-small",
    "medium": "mlx-community/whisper-medium",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}


# --------------------------------------------------------------------------
# data model
# --------------------------------------------------------------------------

@dataclass
class Word:
    start: float
    end: float
    word: str
    probability: float = 1.0


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0

    @property
    def confidence(self) -> float:
        """0-1 confidence. Word probabilities when available, else logprob."""
        if self.words:
            probs = [w.probability for w in self.words if w.probability]
            if probs:
                return sum(probs) / len(probs)
        # avg_logprob is roughly -1.0 (bad) .. 0.0 (perfect)
        import math
        return math.exp(self.avg_logprob) if self.avg_logprob else 0.0


# --------------------------------------------------------------------------
# audio prep
# --------------------------------------------------------------------------

def require_ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if not ff:
        sys.exit("ERROR: ffmpeg not found on PATH. Install with: brew install ffmpeg")
    return ff


def to_wav16k(src: Path, dst: Path, gain_db: float = 0.0) -> Path:
    """Decode to the 16 kHz mono WAV Whisper wants, optionally boosting level.

    Doing this ourselves (rather than letting the backend shell out) keeps
    behaviour identical across backends and lets us lift quiet vocal stems.
    """
    filters = ["aresample=16000", "aformat=channel_layouts=mono"]
    if gain_db:
        filters.insert(0, f"volume={gain_db}dB")
    cmd = [
        require_ffmpeg(), "-nostdin", "-y", "-loglevel", "error",
        "-i", str(src),
        "-vn", "-af", ",".join(filters),
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst


def separate_vocals(src: Path, workdir: Path, python_exe: str) -> Path:
    """Run Demucs to isolate the vocal stem. Returns the stem path.

    Music beds are the single biggest source of garbage lyrics; stripping them
    is worth the extra minutes on anything densely produced.
    """
    out = workdir / "demucs"
    cmd = [
        python_exe, "-m", "demucs",
        "--two-stems", "vocals",
        "-n", "htdemucs",
        "-o", str(out),
        str(src),
    ]
    print(">> separating vocals with demucs (this takes a few minutes)...", file=sys.stderr)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr[-2000:], file=sys.stderr)
        sys.exit(
            "ERROR: demucs failed. Install it with:\n"
            "  scripts/setup.sh --with-separation\n"
            "or re-run without --separate."
        )
    hits = list(out.rglob("vocals.*"))
    if not hits:
        sys.exit("ERROR: demucs produced no vocals stem.")
    print(f">> vocals stem: {hits[0]}", file=sys.stderr)
    return hits[0]


# --------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------

def pick_backend(requested: str) -> str:
    def have(mod: str) -> bool:
        import importlib.util
        return importlib.util.find_spec(mod) is not None

    if requested != "auto":
        return requested
    if have("faster_whisper"):
        return "faster_whisper"
    if have("mlx_whisper"):
        return "mlx_whisper"
    if have("whisper"):
        return "openai_whisper"
    sys.exit(
        "ERROR: no Whisper backend installed. Run:\n"
        "  bash scripts/setup.sh"
    )


def run_faster_whisper(wav: Path, model: str, language: str | None,
                       vad: bool, beam: int) -> tuple[list[Segment], str]:
    from faster_whisper import WhisperModel

    device, compute = "cpu", "int8"
    try:
        import torch
        if torch.cuda.is_available():
            device, compute = "cuda", "float16"
    except Exception:
        pass

    print(f">> faster-whisper: model={model} device={device} compute={compute}", file=sys.stderr)
    wm = WhisperModel(model, device=device, compute_type=compute)

    segments, info = wm.transcribe(
        str(wav),
        language=language,
        beam_size=beam,
        word_timestamps=True,
        initial_prompt=LYRIC_PROMPT,
        # Choruses repeat by design. Conditioning on prior text makes Whisper
        # lock into a loop and emit the same line for the rest of the track.
        condition_on_previous_text=False,
        temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        # VAD is trained on speech and clips sustained sung notes, so it is off
        # unless explicitly asked for.
        vad_filter=vad,
    )

    out: list[Segment] = []
    for s in segments:
        words = [
            Word(start=w.start, end=w.end, word=w.word.strip(),
                 probability=getattr(w, "probability", 1.0) or 0.0)
            for w in (s.words or [])
        ]
        out.append(Segment(
            start=s.start, end=s.end, text=s.text.strip(), words=words,
            avg_logprob=getattr(s, "avg_logprob", 0.0) or 0.0,
            no_speech_prob=getattr(s, "no_speech_prob", 0.0) or 0.0,
        ))
        print(f"   [{fmt_ts(s.start)}] {s.text.strip()[:70]}", file=sys.stderr)
    return out, info.language


def run_mlx_whisper(wav: Path, model: str, language: str | None,
                    beam: int) -> tuple[list[Segment], str]:
    import mlx_whisper

    repo = MLX_MODELS.get(model, model)
    print(f">> mlx-whisper: {repo}", file=sys.stderr)
    res = mlx_whisper.transcribe(
        str(wav),
        path_or_hf_repo=repo,
        language=language,
        word_timestamps=True,
        initial_prompt=LYRIC_PROMPT,
        condition_on_previous_text=False,
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    )
    out: list[Segment] = []
    for s in res.get("segments", []):
        words = [
            Word(start=w["start"], end=w["end"], word=w["word"].strip(),
                 probability=w.get("probability", 1.0))
            for w in s.get("words", []) or []
        ]
        out.append(Segment(
            start=s["start"], end=s["end"], text=s["text"].strip(), words=words,
            avg_logprob=s.get("avg_logprob", 0.0),
            no_speech_prob=s.get("no_speech_prob", 0.0),
        ))
    return out, res.get("language", language or "unknown")


def run_openai_whisper(wav: Path, model: str, language: str | None,
                       beam: int) -> tuple[list[Segment], str]:
    import whisper

    print(f">> openai-whisper: model={model}", file=sys.stderr)
    wm = whisper.load_model(model)
    res = wm.transcribe(
        str(wav),
        language=language,
        beam_size=beam,
        word_timestamps=True,
        initial_prompt=LYRIC_PROMPT,
        condition_on_previous_text=False,
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        verbose=False,
    )
    out: list[Segment] = []
    for s in res.get("segments", []):
        words = [
            Word(start=w["start"], end=w["end"], word=w["word"].strip(),
                 probability=w.get("probability", 1.0))
            for w in s.get("words", []) or []
        ]
        out.append(Segment(
            start=s["start"], end=s["end"], text=s["text"].strip(), words=words,
            avg_logprob=s.get("avg_logprob", 0.0),
            no_speech_prob=s.get("no_speech_prob", 0.0),
        ))
    return out, res.get("language", language or "unknown")


# --------------------------------------------------------------------------
# lyric line building
# --------------------------------------------------------------------------

def build_lines(segments: list[Segment], gap: float = 0.6,
                max_chars: int = 46) -> list[Segment]:
    """Re-cut Whisper segments into singable lyric lines.

    Whisper segments follow prose punctuation, so a line break lands wherever a
    comma happens to fall. Word timings are a better signal: singers breathe
    between lines, and that pause is the real line break.
    """
    words: list[Word] = []
    for s in segments:
        if s.words:
            words.extend(s.words)
    if not words:
        # No word timings (rare) — fall back to the raw segments.
        return segments

    lines: list[Segment] = []
    cur: list[Word] = []

    def flush() -> None:
        if not cur:
            return
        text = " ".join(w.word for w in cur).strip()
        text = " ".join(text.split())
        if text:
            lines.append(Segment(
                start=cur[0].start, end=cur[-1].end, text=text, words=list(cur),
            ))

    for i, w in enumerate(words):
        cur.append(w)
        cur_text = " ".join(x.word for x in cur)
        next_gap = (words[i + 1].start - w.end) if i + 1 < len(words) else 999.0
        ends_clause = w.word.endswith((".", "?", "!", ",", "—"))

        if next_gap >= gap:
            flush(); cur = []
        elif len(cur_text) >= max_chars and (ends_clause or next_gap >= 0.25):
            flush(); cur = []
        elif len(cur_text) >= max_chars * 1.6:
            flush(); cur = []

    flush()
    return lines


def drop_hallucinated_loops(lines: list[Segment], limit: int = 4) -> list[Segment]:
    """Trim runs where the same line repeats far more than a chorus would.

    A real chorus repeats across the track; a hallucination repeats back-to-back
    until the audio ends. Only consecutive runs are collapsed.
    """
    out: list[Segment] = []
    run_key, run_len = None, 0
    for ln in lines:
        key = ln.text.lower().strip(" .,!?")
        if key == run_key:
            run_len += 1
        else:
            run_key, run_len = key, 1
        if run_len <= limit:
            out.append(ln)
    return out


# --------------------------------------------------------------------------
# formatters
# --------------------------------------------------------------------------

def fmt_ts(t: float) -> str:
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m):02d}:{s:05.2f}"


def fmt_srt_ts(t: float) -> str:
    ms = int(round(max(t, 0.0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_txt(lines: list[Segment], path: Path) -> None:
    """Plain lyrics, with a blank line where a musical gap suggests a stanza."""
    buf: list[str] = []
    prev_end = None
    for ln in lines:
        if prev_end is not None and ln.start - prev_end >= 2.0:
            buf.append("")
        buf.append(ln.text)
        prev_end = ln.end
    path.write_text("\n".join(buf) + "\n", encoding="utf-8")


def write_lrc(lines: list[Segment], path: Path, meta: dict) -> None:
    buf = [
        f"[ti:{meta.get('title', path.stem)}]",
        f"[ar:{meta.get('artist', '')}]",
        "[re:audio-lyrics skill (Whisper)]",
        "",
    ]
    for ln in lines:
        buf.append(f"[{fmt_ts(ln.start)}]{ln.text}")
    path.write_text("\n".join(buf) + "\n", encoding="utf-8")


def write_srt(lines: list[Segment], path: Path) -> None:
    buf: list[str] = []
    for i, ln in enumerate(lines, 1):
        buf += [str(i), f"{fmt_srt_ts(ln.start)} --> {fmt_srt_ts(ln.end)}", ln.text, ""]
    path.write_text("\n".join(buf), encoding="utf-8")


def write_json(lines: list[Segment], path: Path, meta: dict) -> None:
    payload = {
        "source": meta,
        "lines": [
            {
                "start": round(ln.start, 3),
                "end": round(ln.end, 3),
                "text": ln.text,
                "confidence": round(ln.confidence, 4),
                "words": [
                    {"start": round(w.start, 3), "end": round(w.end, 3),
                     "word": w.word, "probability": round(w.probability, 4)}
                    for w in ln.words
                ],
            }
            for ln in lines
        ],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_review_md(lines: list[Segment], path: Path, meta: dict,
                    threshold: float = 0.6) -> None:
    """Review sheet: every line, with the shaky ones flagged for a human pass."""
    low = [ln for ln in lines if ln.confidence < threshold]
    buf = [
        f"# Lyric transcription review — {meta.get('title', path.stem)}",
        "",
        f"- **Source:** `{meta.get('file', '')}`",
        f"- **Model:** {meta.get('model')} via {meta.get('backend')}",
        f"- **Language:** {meta.get('language')}",
        f"- **Vocal separation:** {'yes' if meta.get('separated') else 'no'}",
        f"- **Lines:** {len(lines)}  |  **Below {threshold:.0%} confidence:** {len(low)}",
        "",
        "Machine transcription — verify flagged lines against the audio before "
        "using these anywhere that matters.",
        "",
        "| # | Time | Conf | Line |",
        "|---|------|------|------|",
    ]
    for i, ln in enumerate(lines, 1):
        flag = " ⚠️" if ln.confidence < threshold else ""
        text = ln.text.replace("|", "\\|")
        buf.append(f"| {i} | {fmt_ts(ln.start)} | {ln.confidence:.0%}{flag} | {text} |")
    path.write_text("\n".join(buf) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def probe_meta(src: Path) -> dict:
    """Read title/artist tags via ffprobe, if present."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {}
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "quiet", "-print_format", "json",
             "-show_format", str(src)],
            capture_output=True, text=True, check=True,
        )
        tags = json.loads(proc.stdout).get("format", {}).get("tags", {})
        norm = {k.lower(): v for k, v in tags.items()}
        return {
            "title": norm.get("title", ""),
            "artist": norm.get("artist", ""),
            "album": norm.get("album", ""),
        }
    except Exception:
        return {}


def transcribe_one(src: Path, args: argparse.Namespace) -> dict:
    src = src.expanduser().resolve()
    if not src.exists():
        sys.exit(f"ERROR: no such file: {src}")

    outdir = Path(args.outdir).expanduser().resolve() if args.outdir else src.parent
    outdir.mkdir(parents=True, exist_ok=True)
    stem = src.stem

    tags = probe_meta(src)
    print(f"\n=== {src.name} ===", file=sys.stderr)

    with tempfile.TemporaryDirectory(prefix="lyrics-") as tmp:
        tmpd = Path(tmp)
        audio = src
        if args.separate:
            audio = separate_vocals(src, tmpd, sys.executable)
        wav = to_wav16k(audio, tmpd / "audio.wav", gain_db=args.gain)

        backend = pick_backend(args.backend)
        if backend == "faster_whisper":
            segments, lang = run_faster_whisper(
                wav, args.model, args.language, args.vad, args.beam)
        elif backend == "mlx_whisper":
            segments, lang = run_mlx_whisper(wav, args.model, args.language, args.beam)
        else:
            segments, lang = run_openai_whisper(wav, args.model, args.language, args.beam)

    lines = build_lines(segments, gap=args.gap, max_chars=args.max_chars)
    lines = drop_hallucinated_loops(lines, limit=args.repeat_limit)

    meta = {
        "file": str(src),
        "title": tags.get("title") or stem,
        "artist": tags.get("artist", ""),
        "album": tags.get("album", ""),
        "model": args.model,
        "backend": backend,
        "language": lang,
        "separated": bool(args.separate),
    }

    formats = {f.strip().lower() for f in args.formats.split(",") if f.strip()}
    written: list[str] = []
    if "txt" in formats:
        write_txt(lines, outdir / f"{stem}.txt"); written.append(f"{stem}.txt")
    if "lrc" in formats:
        write_lrc(lines, outdir / f"{stem}.lrc", meta); written.append(f"{stem}.lrc")
    if "srt" in formats:
        write_srt(lines, outdir / f"{stem}.srt"); written.append(f"{stem}.srt")
    if "json" in formats:
        write_json(lines, outdir / f"{stem}.json", meta); written.append(f"{stem}.json")
    if "md" in formats:
        write_review_md(lines, outdir / f"{stem}.md", meta); written.append(f"{stem}.md")

    confs = [ln.confidence for ln in lines] or [0.0]
    avg_conf = sum(confs) / len(confs)
    low_n = sum(1 for c in confs if c < 0.6)

    print(
        f">> {len(lines)} lines | avg confidence {avg_conf:.0%} | "
        f"{low_n} low-confidence | wrote: {', '.join(written)} -> {outdir}",
        file=sys.stderr,
    )
    return {"file": str(src), "lines": len(lines), "avg_confidence": round(avg_conf, 3),
            "low_confidence_lines": low_n, "outputs": written, "outdir": str(outdir),
            "language": lang}


def main() -> None:
    p = argparse.ArgumentParser(
        description="Extract lyrics from audio using Whisper.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("inputs", nargs="+", help="audio file(s) or a directory")
    p.add_argument("--outdir", default=None,
                   help="output directory (default: alongside each input)")
    p.add_argument("--model", default="large-v3-turbo",
                   help="whisper model: tiny|base|small|medium|large-v3|large-v3-turbo "
                        "(default: large-v3-turbo)")
    p.add_argument("--backend", default="auto",
                   choices=["auto", "faster_whisper", "mlx_whisper", "openai_whisper"])
    p.add_argument("--language", default=None,
                   help="ISO code, e.g. en. Omit to auto-detect (slower, occasionally wrong)")
    p.add_argument("--formats", default="txt,lrc,json,md",
                   help="comma list of txt,lrc,srt,json,md (default: txt,lrc,json,md)")
    p.add_argument("--separate", action="store_true",
                   help="isolate vocals with demucs first (much better on dense mixes)")
    p.add_argument("--vad", action="store_true",
                   help="enable voice-activity filtering (off by default; clips sung notes)")
    p.add_argument("--gain", type=float, default=0.0,
                   help="pre-amp in dB, useful for quiet vocal stems (e.g. 6)")
    p.add_argument("--beam", type=int, default=5, help="beam size (default: 5)")
    p.add_argument("--gap", type=float, default=0.6,
                   help="silence in seconds that starts a new lyric line (default: 0.6)")
    p.add_argument("--max-chars", type=int, default=46,
                   help="soft max characters per lyric line (default: 46)")
    p.add_argument("--repeat-limit", type=int, default=4,
                   help="max consecutive identical lines kept (default: 4)")
    p.add_argument("--json-summary", action="store_true",
                   help="print a machine-readable summary to stdout")
    args = p.parse_args()

    targets: list[Path] = []
    for raw in args.inputs:
        path = Path(raw).expanduser()
        if path.is_dir():
            targets += sorted(f for f in path.iterdir() if f.suffix.lower() in AUDIO_EXTS)
        else:
            targets.append(path)
    if not targets:
        sys.exit("ERROR: no audio files found.")

    results = [transcribe_one(t, args) for t in targets]
    if args.json_summary:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
