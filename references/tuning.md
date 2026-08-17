# Tuning reference

Full flag set, failure diagnosis, and runtime tradeoffs for `scripts/transcribe.py`.

## Flags

| Flag | Default | Notes |
|---|---|---|
| `--model` | `large-v3-turbo` | `tiny`/`base`/`small`/`medium`/`large-v3`/`large-v3-turbo` |
| `--backend` | `auto` | `faster_whisper`, `mlx_whisper`, `openai_whisper` |
| `--language` | auto-detect | ISO code. Set it when known — faster and safer |
| `--formats` | `txt,lrc,json,md` | Any of `txt,lrc,srt,json,md` |
| `--separate` | off | Demucs vocal isolation before transcription |
| `--vad` | off | Voice-activity filter; clips sung notes, use only on speech |
| `--gain` | `0` | Pre-amp dB, for quiet vocal stems |
| `--beam` | `5` | Lower to 1 for a fast rough pass |
| `--gap` | `0.6` | Seconds of silence that starts a new lyric line |
| `--max-chars` | `46` | Soft line-length cap |
| `--repeat-limit` | `4` | Consecutive identical lines kept before trimming |
| `--outdir` | input's folder | Output directory |
| `--json-summary` | off | Machine-readable summary on stdout |

## Diagnosing a bad pass

**A line repeats to the end of the track.** Hallucination loop. The
`--repeat-limit` trim catches most of it after the fact; the real fix is
`--separate`, since loops start where the model loses the vocal in the mix.

**Whole sections missing.** The vocal is buried. Try `--separate --gain 6`.
Confirm `--vad` is not on.

**Lines break in odd places.** Adjust `--gap`. Raise it (0.9) for legato
singing where phrases run together; lower it (0.4) for rapid delivery.

**Wrong language detected.** Common when a track opens with an instrumental
intro. Pass `--language` explicitly.

**Nonsense words in the instrumental intro/outro.** Whisper inventing speech
from music. Harmless — delete those lines, or separate first.

## Model tradeoffs

Rough wall-clock on Apple Silicon (CPU int8, per 4-minute track):

| Model | Time | Use for |
|---|---|---|
| `small` | ~30s | Quick check that a file is transcribable |
| `medium` | ~1.5 min | Decent draft |
| `large-v3-turbo` | ~1-2 min | Default; near-large quality, much faster |
| `large-v3` | ~4-6 min | Final pass on a track that matters |

Add ~3-6 minutes per track for `--separate`.

## Backends

`faster_whisper` (CTranslate2) is the default: reliable wheels, good CPU int8
performance, accurate word timestamps.

`mlx_whisper` is Apple-Silicon-native and faster when its wheel installs
cleanly. `setup.sh` attempts it and silently moves on if unavailable.

`openai_whisper` is the reference implementation — slowest, only worth
selecting to rule out a backend-specific bug.

CUDA machines automatically use `float16` on GPU; everything else runs
`int8` on CPU.

## Vocal separation

`setup.sh --with-separation` installs Demucs, which pulls in PyTorch (~2-3 GB).
Demucs lags Python releases, so the install is best-effort and setup will not
fail if it breaks — transcription still works, only `--separate` is lost.

The `htdemucs` two-stem split (vocals / everything else) is what the script
uses; it is the fastest configuration and the other stems are irrelevant here.

## Confidence

Per-line confidence is the mean of word probabilities. Below 60% is flagged in
the `.md` sheet. Low confidence usually means overlapping instrumentation,
harmonies or doubled vocals, or heavy processing (autotune, vocoder) — not
necessarily a wrong transcription, but always a line worth checking.
