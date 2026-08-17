# audio-lyrics

A [Claude Code](https://claude.com/claude-code) skill that extracts lyrics and
transcripts from audio files using OpenAI's Whisper models — running entirely on
your own machine, with word-level timestamps and synced `.lrc` output.

No API keys. No uploads. No per-minute billing. The audio never leaves your
computer.

Ask Claude *"extract the lyrics from this MP3"* and it picks up the skill, runs
the transcription, and reports back which lines need a human ear. The scripts
also work standalone from the command line, with or without Claude Code.

---

## Table of contents

- [What this actually does](#what-this-actually-does)
- [Why not just run Whisper?](#why-not-just-run-whisper)
- [Requirements](#requirements)
- [Which surface should you install this on?](#which-surface-should-you-install-this-on)
- [Installation — Claude Code (CLI)](#installation--claude-code-cli)
- [Installation — Claude Desktop and claude.ai](#installation--claude-desktop-and-claudeai)
- [Installation — standalone CLI (run.py)](#installation--standalone-cli)
- [What setup.sh does](#what-setupsh-does)
- [Model downloads](#model-downloads)
- [Verifying the install](#verifying-the-install)
- [Quick start](#quick-start)
- [Usage in conversation](#usage-in-conversation)
- [Command-line reference](#command-line-reference)
- [Output formats](#output-formats)
- [Reading the confidence scores](#reading-the-confidence-scores)
- [Worked examples](#worked-examples)
- [Vocal separation](#vocal-separation)
- [Choosing a model](#choosing-a-model)
- [Backends](#backends)
- [Accuracy](#accuracy)
- [Troubleshooting](#troubleshooting)
- [How it works](#how-it-works)
- [Uninstalling](#uninstalling)
- [Scope and licensing](#scope-and-licensing)

---

## What this actually does

Given an audio file, the skill:

1. **Decodes** it to 16 kHz mono WAV with ffmpeg (Whisper's native input format),
   optionally boosting a quiet signal first.
2. **Optionally isolates the vocal stem** with Demucs, stripping the instrumental
   bed that causes most transcription errors on produced music.
3. **Transcribes** with Whisper using parameters tuned for singing rather than
   speech, requesting word-level timestamps.
4. **Rebuilds lyric lines** from those word timings — breaking where the singer
   actually pauses, not where the model put a comma.
5. **Trims hallucination loops**, where a model that lost the vocal repeats one
   line to the end of the track.
6. **Writes five output formats**, including a review sheet that flags every
   low-confidence line for a human check.

Inputs supported: `.mp3`, `.m4a`, `.wav`, `.flac`, `.aac`, `.ogg`, `.opus`,
`.wma`, `.aiff`, plus `.mp4` / `.mov` (audio track extracted). Anything ffmpeg
can decode will generally work; that list is what the batch-a-directory mode
picks up automatically.

It works equally well on spoken-word audio — interviews, podcasts, voice memos —
where the music-specific tuning is harmless and the `.srt` output is what you
want.

## Why not just run Whisper?

Whisper is trained on **speech**. Pointed at music it fails in three specific,
reproducible ways, and a plain `whisper song.mp3` walks straight into all three:

| Failure | Cause | What this skill does |
|---|---|---|
| The last chorus repeats to the end of the track | `condition_on_previous_text` makes the model echo itself once lyrics start repeating | Disabled |
| Whole sung lines silently vanish | Voice-activity detection is speech-tuned and cuts sustained notes | VAD off by default |
| Lyrics come out as prose paragraphs | Segments follow punctuation, not breath | Lines rebuilt from word timings |

That third one is the most interesting. Whisper's own segments break wherever a
comma happens to land, which produces something that reads like a transcript of
someone *describing* a song. Singers breathe at the **ends of lines**, so the
silence between two words is a far better break signal than punctuation. This
skill discards Whisper's segmentation entirely and re-cuts from word-level
timestamps.

There is also a fourth, quieter failure this guards against: a weaker model
tends to fail by **omission** rather than by error — it stops transcribing
before the track ends and gives you no indication it did so. The `.json` output
records the exact time span covered so you can catch this.

---

## Requirements

| Requirement | Notes |
|---|---|
| **Python 3.9+** | 3.13 tested. Used only to build an isolated venv |
| **ffmpeg** | Must be on `PATH`. Also provides `ffprobe` for reading tags |
| **~2 GB disk** | Venv plus the default model |
| **~3 GB more** | If you use `large-v3` (downloaded once, then cached) |
| **~3 GB more** | If you install Demucs for vocal separation (pulls PyTorch) |

A GPU is **not** required. Everything runs on CPU by default; CUDA is used
automatically if present.

### Installing ffmpeg

```bash
# macOS
brew install ffmpeg

# Debian / Ubuntu
sudo apt update && sudo apt install ffmpeg

# Fedora
sudo dnf install ffmpeg

# Windows (PowerShell, via winget)
winget install Gyan.FFmpeg
```

Verify with `ffmpeg -version`. If that fails, nothing else here will work —
ffmpeg is what decodes your audio.

---

## Which surface should you install this on?

Skills run in different environments depending on the Claude product, and that
difference matters a great deal here. This skill shells out to `ffmpeg`,
installs Python packages into a local venv, and downloads multi-gigabyte model
weights — all of which need a real machine with network access and persistent
disk.

| Surface | Transcription runs? | Install method |
|---|---|---|
| **Claude Code (CLI)** | ✅ Yes — the intended home | Clone into `~/.claude/skills/` |
| **Standalone CLI** (no Claude) | ✅ Yes | Clone anywhere, run the script |
| **Claude Desktop / claude.ai** | ⚠️ Guidance only — see below | Upload a `.zip` in Settings |

**The honest caveat for Claude Desktop and claude.ai:** custom skills there
execute inside Anthropic's sandboxed code-execution container, which has
[varying or no network access depending on your settings](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
and no guarantee that `ffmpeg` is present or that multi-GB model weights can be
downloaded. You can upload this skill there and Claude will happily read its
guidance — the tuning knowledge, the flag reference, how to interpret confidence
— but **the actual transcription is not expected to run** in that sandbox.

If you want working transcription, install on Claude Code or use the standalone
CLI. Both run on your own machine, where ffmpeg and the model cache live.

---

## Installation — Claude Code (CLI)

This is the intended way to use the skill.

Claude Code discovers skills from the filesystem; there's no upload step and no
API involved. Clone the repo directly into your skills directory:

```bash
# Personal — available in every project
git clone https://github.com/blizzardcldasl/audio-lyrics-skill ~/.claude/skills/audio-lyrics

# Then build the environment
bash ~/.claude/skills/audio-lyrics/scripts/setup.sh
```

To scope it to a single project instead, clone into that project:

```bash
git clone https://github.com/blizzardcldasl/audio-lyrics-skill .claude/skills/audio-lyrics
bash .claude/skills/audio-lyrics/scripts/setup.sh
```

**Keep the directory name `audio-lyrics`** — it must match the `name:` field in
SKILL.md. Start a new Claude Code session if the skill doesn't appear
immediately; Claude loads skill metadata at startup.

Confirm it registered by asking Claude *"what skills do you have available?"*, or
just ask it to transcribe something.

### Updating

```bash
cd ~/.claude/skills/audio-lyrics && git pull
```

The venv and downloaded models are gitignored, so they survive an update. Re-run
`scripts/setup.sh` after a pull if the dependencies changed.

---

## Installation — Claude Desktop and claude.ai

Read [the caveat above](#which-surface-should-you-install-this-on) first: on
these surfaces the skill supplies **knowledge, not working transcription**.

**Prerequisites:** a Pro, Max, Team, or Enterprise plan, with code execution
enabled under **Settings → Capabilities**.

**Step 1 — build the zip.** claude.ai expects a zip containing a single
top-level folder with `SKILL.md` at its root:

```bash
bash scripts/package.sh
```

That writes `dist/audio-lyrics.zip` and prints its contents. It deliberately
excludes the venv, caches, and any stray output files.

**Step 2 — upload it.** In Claude Desktop or claude.ai, go to
**Settings → Features → Skills**, choose to upload a skill, select
`dist/audio-lyrics.zip`, and toggle it on.

**Step 3 — use it.** Claude will draw on the skill when you ask about lyric
transcription, Whisper tuning, or interpreting confidence scores.

Two things to know about skills on these surfaces:

- **They're per-user.** Custom skills on claude.ai are individual to your
  account — they aren't shared org-wide and can't be centrally managed by
  admins. Each teammate uploads their own copy.
- **They don't sync.** A skill uploaded to claude.ai is not available in Claude
  Code or via the API, and vice versa. Each surface is managed separately.

---

## Installation — standalone CLI

Nothing here depends on Claude at all. If Claude Desktop can't run the
transcription (it can't — see above) and you don't use Claude Code, this is your
path. The repo is a perfectly good command-line tool on its own.

### Option A — `run.py`, the self-bootstrapping launcher (easiest)

```bash
git clone https://github.com/blizzardcldasl/audio-lyrics-skill
cd audio-lyrics-skill
python3 run.py song.mp3
```

That's the whole install. No venv to create, no venv to activate, no paths to
remember. On first use `run.py` creates the virtualenv, installs the
dependencies (and, on Apple Silicon, tries the faster native backend), then
transcribes. Every subsequent run detects the existing environment and skips
straight to work.

Every flag is passed through to the transcriber:

```bash
python3 run.py song.mp3 --model large-v3 --language en
python3 run.py ~/Music/album/ --outdir ./lyrics --formats lrc,txt
python3 run.py --help              # full option list
python3 run.py --setup             # build the environment, don't transcribe
```

`--setup` is useful for warming everything up ahead of time — on a machine
you'll later use offline, or before a batch job.

Requirements are just Python 3.9+ and ffmpeg. If ffmpeg is missing, `run.py`
stops immediately with the install command for your platform rather than failing
somewhere deep in a decode.

### Option B — your own environment

If you'd rather manage dependencies yourself (an existing venv, conda, uv,
system packages):

```bash
git clone https://github.com/blizzardcldasl/audio-lyrics-skill
cd audio-lyrics-skill

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/transcribe.py song.mp3
```

`requirements.txt` pins only the core backend. The optional extras — Apple
Silicon acceleration and vocal separation — are listed there as comments, since
both are large and neither is needed for a working install:

```bash
pip install mlx-whisper    # Apple Silicon, faster
pip install demucs         # enables --separate (pulls PyTorch, several GB)
```

### A shell alias, either way

```bash
alias lyrics="python3 $HOME/audio-lyrics-skill/run.py"

# then simply
lyrics song.mp3 --language en
```

### Scripting against it

Diagnostics go to stderr and `--json-summary` goes to stdout, including on the
very first bootstrapping run, so this is safe to pipe:

```bash
python3 run.py song.mp3 --json-summary 2>/dev/null | jq '.[0].avg_confidence'
```

---

## What setup.sh does

It builds a **self-contained virtualenv inside the skill directory** (`.venv/`)
and installs the transcription stack there. It never touches your system Python
and never runs `sudo`. Concretely:

1. Checks that ffmpeg is present, and stops with a clear message if not
2. Creates `.venv/` if it doesn't exist (re-running is safe and idempotent)
3. Installs `faster-whisper`, the default backend
4. On Apple Silicon, additionally attempts `mlx-whisper` — best-effort, and
   setup succeeds normally if the wheel isn't available for your Python version
5. With `--with-separation`, additionally installs Demucs
6. Prints which backends ended up available

```bash
# Standard install
bash scripts/setup.sh

# Also install Demucs for vocal isolation (several GB, pulls PyTorch)
bash scripts/setup.sh --with-separation
```

Pip is invoked with `--timeout 120 --retries 5`, because the default 15-second
socket timeout tends to drop these multi-hundred-megabyte ML wheels on a slow
or flaky connection.

### Model downloads

Models are **not** bundled. The first run with a given model downloads it from
Hugging Face into `~/.cache/huggingface/` and caches it permanently:

| Model | Download | First-run wait |
|---|---|---|
| `small` | ~154 MB | under a minute |
| `medium` | ~1.5 GB | a few minutes |
| `large-v3-turbo` (default) | ~1.6 GB | a few minutes |
| `large-v3` | ~3 GB | five-ish minutes |

Subsequent runs load from cache instantly. If you're working offline, run once
online first to warm the cache.

---

## Verifying the install

```bash
cd ~/.claude/skills/audio-lyrics

# 1. ffmpeg present?
ffmpeg -version | head -1

# 2. Backends installed?
./.venv/bin/python -c "import faster_whisper; print('faster-whisper OK')"

# 3. CLI responds?
./.venv/bin/python scripts/transcribe.py --help

# 4. End-to-end on a real file with the smallest model
./.venv/bin/python scripts/transcribe.py yourfile.mp3 --model small --formats txt
```

Step 4 is the real test — it exercises ffmpeg decode, model download, and
transcription together. Use `--model small` so you're not waiting on a 3 GB
download just to confirm the plumbing works.

---

## Quick start

```bash
PY=~/.claude/skills/audio-lyrics/.venv/bin/python
SC=~/.claude/skills/audio-lyrics/scripts/transcribe.py

$PY $SC song.mp3
```

Writes `song.txt`, `song.lrc`, `song.json`, and `song.md` **next to the input
file**. Use `--outdir` to send them elsewhere.

Sensible first real invocation, if you know the language:

```bash
$PY $SC song.mp3 --language en --model large-v3
```

---

## Usage in conversation

In Claude Code you don't invoke the script by hand. Say what you want:

- *"Extract the lyrics from ~/Music/demo.mp3"*
- *"Transcribe this interview and give me subtitles"*
- *"Make an LRC file for this track"*
- *"Get the words out of these three MP3s and put them in ./lyrics"*

Claude runs the transcription, then reports the line count, average confidence,
and how many lines were flagged as uncertain. Useful follow-ups:

- *"Which lines are low confidence?"* — reads the review sheet
- *"Re-run that with vocal separation"* — adds `--separate`
- *"That timing is off, make the lines shorter"* — tunes `--gap` / `--max-chars`

Because the skill reports confidence rather than just handing over text, Claude
can tell you *where* to listen instead of implying the whole transcript is
trustworthy.

On Claude Desktop and claude.ai the same questions work, but Claude answers from
the skill's *knowledge* — how to tune the run, what a confidence score means,
which flag fixes which failure — rather than transcribing the file itself. Run
the transcription locally and bring the results back if you want help
interpreting them.

---

## Command-line reference

```
transcribe.py [-h] [--outdir OUTDIR] [--model MODEL] [--backend BACKEND]
              [--language LANGUAGE] [--formats FORMATS] [--separate] [--vad]
              [--gain GAIN] [--beam BEAM] [--gap GAP] [--max-chars MAX_CHARS]
              [--repeat-limit REPEAT_LIMIT] [--json-summary]
              inputs [inputs ...]
```

### Positional

**`inputs`** — one or more audio files, or a directory. Passing a directory
transcribes every recognised audio file inside it (non-recursively). Shell globs
work: `*.mp3`.

### Options

| Flag | Default | Description |
|---|---|---|
| `--outdir DIR` | input's folder | Where to write outputs. Created if missing |
| `--model NAME` | `large-v3-turbo` | `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo` |
| `--backend NAME` | `auto` | `auto`, `faster_whisper`, `mlx_whisper`, `openai_whisper` |
| `--language CODE` | auto-detect | ISO 639-1 code, e.g. `en`, `es`, `fr`, `ja` |
| `--formats LIST` | `txt,lrc,json,md` | Comma-separated: `txt`, `lrc`, `srt`, `json`, `md` |
| `--separate` | off | Isolate vocals with Demucs before transcribing |
| `--vad` | off | Enable voice-activity filtering. **Speech only** — clips sung notes |
| `--gain DB` | `0` | Pre-amplify by N dB. Useful for quiet vocal stems, e.g. `6` |
| `--beam N` | `5` | Beam search width. `1` is faster and slightly worse |
| `--gap SECONDS` | `0.6` | Silence duration that starts a new lyric line |
| `--max-chars N` | `46` | Soft maximum line length. Lines may slightly exceed it |
| `--repeat-limit N` | `4` | Max consecutive identical lines kept before trimming |
| `--json-summary` | off | Print a machine-readable summary to stdout |

Note that `--language` both speeds things up and removes a failure mode: on a
track with a long instrumental intro, auto-detection sometimes guesses from the
music rather than the vocals and picks the wrong language for the whole file.

### Exit codes and streams

Progress and diagnostics go to **stderr**, so `--json-summary` on **stdout**
stays clean for piping:

```bash
$PY $SC song.mp3 --json-summary 2>/dev/null | jq '.[0].avg_confidence'
```

Non-zero exit means a hard failure (missing ffmpeg, unreadable file, no backend
installed); the message names the cause and the fix.

---

## Output formats

Select with `--formats`. Examples below use invented placeholder text.

### `.txt` — plain lyrics

Blank lines mark stanza breaks, inferred from gaps of 2 seconds or more.

```
First line of the verse
Second line of the verse

First line of the chorus
Second line of the chorus
```

### `.lrc` — synced lyrics

Standard LRC, readable by most music players (foobar2000, Navidrome, Poweramp,
MusicBee, iOS shortcuts). Metadata tags come from the file's own ID3 tags when
present.

```
[ti:Track Title]
[ar:Artist Name]
[re:audio-lyrics skill (Whisper)]

[00:12.40]First line of the verse
[00:16.85]Second line of the verse
```

### `.srt` — subtitles

Standard SubRip, for video editors and players.

```
1
00:00:12,400 --> 00:00:16,850
First line of the verse
```

### `.json` — full data

Every line with its confidence, plus every word with start, end, and
probability. This is what you want for building sync tools, karaoke displays, or
your own analysis.

```json
{
  "source": {
    "file": "/path/to/song.mp3",
    "title": "Track Title",
    "artist": "Artist Name",
    "model": "large-v3",
    "backend": "faster_whisper",
    "language": "en",
    "separated": false
  },
  "lines": [
    {
      "start": 12.4,
      "end": 16.85,
      "text": "First line of the verse",
      "confidence": 0.94,
      "words": [
        {"start": 12.4, "end": 12.72, "word": "First", "probability": 0.981}
      ]
    }
  ]
}
```

### `.md` — review sheet

A table of every line with its timestamp and confidence, with anything below 60%
marked ⚠️, plus a header summarising the run. This is the file to open first.

---

## Reading the confidence scores

**This is the most important section in this README.**

Whisper writes fluent, natural-sounding English when it mishears. A wrong line
reads exactly like a correct one — correct grammar, plausible vocabulary, right
emotional register. You **cannot** find errors by proofreading the text, because
there is nothing textually wrong with them.

Per-line confidence is the only signal that separates a correct transcription
from a confident invention. Treat it as the primary output, not a footnote.

Per-line confidence is the mean of the underlying word probabilities:

| Confidence | Interpretation |
|---|---|
| 90%+ | Reliable. Spot-check only |
| 75–90% | Generally right; skim against the audio |
| 60–75% | Suspect. Listen to these |
| <60% | Flagged ⚠️. Assume wrong until verified |

Low confidence usually means overlapping instrumentation, harmonies or doubled
vocals, or heavy processing (autotune, vocoder) — not necessarily a wrong
transcription, but always a line worth checking.

**Rule of thumb:** if the average lands below ~70%, don't hand-correct the
output. Re-run with `--separate` instead; you'll fix more in one pass than an
hour of manual editing would.

---

## Worked examples

**A single song, best quality**

```bash
$PY $SC track.mp3 --model large-v3 --language en
```

**A densely produced track where the first pass was poor**

```bash
$PY $SC track.mp3 --separate --gain 6 --language en --model large-v3
```

**A whole album into a separate folder**

```bash
$PY $SC ~/Music/album/ --outdir ./lyrics --language en
```

**Subtitles for an interview, nothing else**

```bash
$PY $SC interview.m4a --formats srt,txt --language en
```

**A fast rough pass, just to see if a file is usable**

```bash
$PY $SC track.mp3 --model small --beam 1 --formats txt
```

**Batch a folder and collect the stats as JSON**

```bash
$PY $SC ~/Music/demos/ --outdir ./out --json-summary 2>/dev/null > results.json
```

**Shorter lines, for a karaoke-style display**

```bash
$PY $SC track.mp3 --gap 0.4 --max-chars 32 --formats lrc,json
```

**Paths with spaces or apostrophes** — always quote them:

```bash
$PY $SC "~/Music/Artist's Demo - Take 3.wav"
```

---

## Vocal separation

`--separate` runs [Demucs](https://github.com/adefossez/demucs) first, splitting
the track into a vocal stem and everything else, then transcribes only the
vocals.

This is **the single largest quality lever** on produced music. Loud
instrumentation is what breaks transcription — not difficult singing. If a first
pass comes back poor on a full mix, reach for this before anything else.

```bash
bash scripts/setup.sh --with-separation     # one-time install
$PY $SC track.mp3 --separate --gain 6
```

Costs and caveats:

- Adds roughly 3–6 minutes per track on CPU
- Installs PyTorch — several GB of disk
- Demucs lags new Python releases, so the install is **best-effort**. If it
  fails, setup still succeeds and normal transcription still works; you just
  won't have `--separate`
- Isolated vocals often sit at a low level, so pair it with `--gain 6`

The skill uses the `htdemucs` two-stem split (vocals / accompaniment), which is
the fastest configuration — the other stems aren't useful here.

---

## Choosing a model

Rough wall-clock on Apple Silicon CPU (int8), per 4-minute track:

| Model | Time | Use for |
|---|---|---|
| `tiny` / `base` | ~15s | Little beyond checking the pipeline runs |
| `small` | ~30s | Quick check that a file is transcribable at all |
| `medium` | ~1.5 min | Decent draft |
| `large-v3-turbo` | ~1–2 min | **Default.** Near-large quality, much faster |
| `large-v3` | ~4–6 min | Final pass on a track that matters |

Add ~3–6 minutes per track for `--separate`. CUDA hardware is several times
faster across the board.

The jump from `small` to `large-v3` is not a marginal one — see the accuracy
table below, and note that it's partly a *coverage* difference, not just an
accuracy difference.

---

## Backends

Auto-detected in this order, overridable with `--backend`:

**`faster_whisper`** (CTranslate2) — the default. Reliable wheels across
platforms, strong CPU int8 performance, accurate word timestamps. Use this
unless you have a reason not to.

**`mlx_whisper`** — Apple-Silicon-native via MLX, noticeably faster on M-series
hardware when its wheel installs cleanly. Setup attempts it automatically on
macOS ARM and moves on silently if unavailable.

**`openai_whisper`** — the original reference implementation. Slowest of the
three; mainly useful for ruling out a backend-specific bug.

Device selection is automatic: CUDA machines get `float16` on GPU, everything
else runs `int8` on CPU.

---

## Accuracy

Measured on real vocal tracks, transcribed **without** vocal separation:

| Track | Model | Lines | Avg confidence | Flagged <60% |
|---|---|---|---|---|
| 4:48 vocal-forward (MP3) | `small` | 44 | 74.6% | 7 |
| 4:48 vocal-forward (MP3) | `large-v3` | 47 | 86.5% | 2 |
| 2:52 studio mix (WAV) | `large-v3` | 31 | 94.2% | 0 |

On the third track, a human listening check found **one** incorrect word across
366 timed words.

The first two rows are the same audio at two model sizes, and the difference
isn't only accuracy: `small` stopped transcribing about 14 seconds before
`large-v3` did. It was dropping the tail of the track outright. A weaker model
fails by omission as much as by error, and omission is much harder to notice —
which is why the `.json` output records the exact span covered.

---

## Troubleshooting

**`ERROR: ffmpeg not found on PATH`**
Install ffmpeg (see [Requirements](#requirements)). If it's installed but not
found, your shell's `PATH` doesn't include it — check with `which ffmpeg`.

**`ERROR: no Whisper backend installed`**
Run `bash scripts/setup.sh`. If you're calling `python` directly, make sure
you're using the venv's interpreter (`./.venv/bin/python`), not system Python.

**Pip times out during setup**
Already mitigated with `--timeout 120 --retries 5`. On a very slow connection,
re-run `setup.sh` — it's idempotent and resumes from what's cached.

**A line repeats over and over to the end of the track**
A hallucination loop. `--repeat-limit` trims it after the fact, but the real fix
is `--separate` — loops start where the model loses the vocal in the mix.

**Whole sections are missing**
The vocal is buried or the file is quiet. Try `--separate --gain 6`. Confirm you
haven't enabled `--vad`, which cuts sustained notes.

**Transcription stops before the track ends**
Usually a model-capacity issue. Move up to `--model large-v3`. Check the span in
the `.json` against the real duration.

**Lines break in strange places**
Tune `--gap`. Raise it (`0.9`) for legato singing where phrases run together;
lower it (`0.4`) for rapid delivery.

**Wrong language detected**
Common when a track opens with an instrumental intro. Pass `--language`
explicitly.

**Nonsense words over the intro or outro**
Whisper inventing speech from instrumental music. Harmless — delete those lines,
or use `--separate`.

**Demucs fails to install**
Expected on newer Python versions; Demucs lags releases. Transcription still
works, you just lose `--separate`. Consider a Python 3.11 venv if you need it.

**It's very slow**
You're on CPU, which is normal. Use `--model large-v3-turbo` (the default) or
`small`, and `--beam 1`. Skip `--separate` unless you need it.

---

## How it works

```
input audio
    │
    ├─ (optional) demucs htdemucs ──► vocal stem
    │
    ├─ ffmpeg ──► 16 kHz mono WAV  (+ optional gain)
    │
    ├─ Whisper transcription
    │     condition_on_previous_text = False   ← no chorus loops
    │     vad_filter = False                   ← keep sustained notes
    │     word_timestamps = True
    │     temperature fallback 0.0 → 1.0
    │     lyric-oriented initial_prompt
    │
    ├─ rebuild lines from word timings (--gap, --max-chars)
    │
    ├─ trim consecutive duplicate runs (--repeat-limit)
    │
    └─ write txt / lrc / srt / json / md
```

The repository is small and readable:

```
SKILL.md                 Skill definition Claude loads
scripts/transcribe.py    The engine — backends, line building, formatters
scripts/setup.sh         Venv creation and dependency install
scripts/package.sh       Builds dist/audio-lyrics.zip for claude.ai upload
references/tuning.md     Full flag set, failure diagnosis, tradeoffs
```

`references/tuning.md` is loaded on demand rather than up front, keeping the
skill's always-resident footprint small.

---

## Uninstalling

```bash
rm -rf ~/.claude/skills/audio-lyrics     # skill + its venv
rm -rf ~/.cache/huggingface              # cached models (shared with other tools — check first)
```

The venv lives inside the skill directory, so removing that folder removes every
dependency this installed. Nothing was written to system Python.

---

## Scope and licensing

Intended for transcribing audio you own or have rights to — your own recordings,
client work, interviews, and personal sync or subtitle projects. The output is a
machine transcript for reference and production use.

Published song lyrics remain the rightsholder's property. Don't republish
transcripts of commercial music you don't have rights to.

## Contributing

Issues and pull requests welcome. Useful contributions: additional output
formats, backend support, and tuning defaults validated against genres beyond
those tested here.

## License

MIT — see [LICENSE](LICENSE).
