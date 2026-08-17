---
name: audio-lyrics
description: Extract lyrics or transcripts from audio files (MP3, M4A, WAV, FLAC) using Whisper, with word-level timestamps and synced LRC output. Use when asked to "transcribe this song", "extract lyrics from an MP3", "get the words from this audio", "make an LRC file", "sync lyrics", "transcribe audio", or "what are the lyrics in this file".
license: MIT
metadata:
  author: actiller
  version: "1.0"
---

# Audio Lyrics Extraction

Transcribe sung or spoken audio to text with word-level timing, using Whisper
locally. No API calls, no upload — the audio never leaves the machine.

## Quick start

```bash
SKILL=~/.claude/skills/audio-lyrics
$SKILL/.venv/bin/python $SKILL/scripts/transcribe.py song.mp3
```

Writes `song.txt`, `song.lrc`, `song.json`, and `song.md` next to the input.

First run on a new machine (or if the venv is missing):

```bash
bash ~/.claude/skills/audio-lyrics/scripts/setup.sh
```

Requires `ffmpeg` on PATH (`brew install ffmpeg`). Setup builds a self-contained
venv inside the skill directory — it never touches system Python.

## Songs are not podcasts

Whisper is trained on speech. Applied naively to music it fails in three
specific, predictable ways, and the script's defaults exist to counter each:

| Failure | Cause | Default in this skill |
|---|---|---|
| The last chorus repeats forever | `condition_on_previous_text` makes the model echo itself once lyrics repeat | Set to `False` |
| Whole sung lines vanish | VAD is tuned for speech and cuts sustained notes | `vad_filter` off unless `--vad` |
| Lyrics come out as prose paragraphs | Segments follow punctuation, not breath | Lines rebuilt from word timings |

Line breaks are derived from where the singer actually pauses (`--gap`,
default 0.6s), not from where Whisper put a comma.

## Choosing an approach

**Start plain.** Run the default and read the review sheet (`.md`) before
reaching for anything heavier.

**Add `--separate` when the mix is dense.** Demucs isolates the vocal stem
before transcription. This is the single largest quality gain on produced
music — loud instrumentation is what breaks transcription, not the singing. It
costs several minutes per track and needs `setup.sh --with-separation`.

**Raise `--gain` for quiet stems.** After separation, vocals often sit low; `--gain 6` helps.

**Use `--language en`** (or the right code) when you know it. Auto-detection
costs time and occasionally guesses wrong on instrumental intros.

`--model large-v3` beats the default `large-v3-turbo` on accuracy at roughly
2-3x the runtime. Worth it for a final pass on a track that matters.

## Common invocations

```bash
# Dense mix, known language, best accuracy
$PY transcribe.py track.mp3 --separate --gain 6 --language en --model large-v3

# A whole album into one folder
$PY transcribe.py ~/Music/album/ --outdir ./lyrics --language en

# Subtitles for a video
$PY transcribe.py interview.m4a --formats srt,txt

# Machine-readable result for scripting
$PY transcribe.py track.mp3 --json-summary
```

## Outputs

| File | Contents |
|---|---|
| `.txt` | Plain lyric lines, blank line between stanzas |
| `.lrc` | `[mm:ss.xx]` synced lyrics for music players |
| `.srt` | Standard subtitles |
| `.json` | Every word with start, end, and probability |
| `.md` | Review table; lines under 60% confidence flagged ⚠️ |

Select with `--formats txt,lrc,srt,json,md`.

## Reading the results

The `.md` review sheet is the deliverable to look at first. Report the average
confidence and the flagged-line count, and treat anything flagged as unverified
— Whisper produces fluent, plausible text when it mishears, so low-confidence
lines read just as naturally as correct ones. Confidence is the only signal that
separates them.

If average confidence is below ~70%, re-run with `--separate` rather than
hand-correcting the output.

## Tuning reference

`references/tuning.md` covers the full flag set, failure diagnosis, and
model/runtime tradeoffs. Read it when a first pass comes back poor.

## Scope

Transcribing audio the user owns or has rights to. The output is a machine
transcript for personal reference, sync, or subtitle work — published song
lyrics remain the rightsholder's; don't republish transcripts of commercial
music.
