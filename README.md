# transcritor

**English** · [Português](README.pt-BR.md)

[![Tests](https://github.com/guigui-zito/transcritor/actions/workflows/tests.yml/badge.svg)](https://github.com/guigui-zito/transcritor/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/github/license/guigui-zito/transcritor)](LICENSE)

**Fully offline** audio and video transcription for **Brazilian Portuguese** and **English**, built on
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper large-v3 via CTranslate2).

![Transcribing the example file, then showing the text and the subtitles](docs/demo.gif)

<sub>A real run on an RTX 5060 with the public-domain example below. The ~7 s model loading was
shortened in the GIF; everything else runs at real speed.</sub>

## The problem

Meetings, classes, interviews and WhatsApp voice notes pile up as audio nobody has time to listen to
again. Cloud transcription services mean sending private conversations to a third party, and most
tools are tuned for English. With Brazilian Portuguese, plain Whisper often confuses it with Spanish,
outputs whole passages in lowercase without punctuation or accents, and translates the English parts
of a mixed Portuguese/English meeting instead of transcribing them.

## The solution

A command-line tool and a small web page that run entirely on your own computer:

- **Language detected per segment**, limited to Portuguese and English, so mixed meetings keep each
  part in its own language.
- **Quality checks on every segment**: loops, low confidence, missing punctuation and lost speech are
  detected and the segment is decoded again with a different strategy.
- **Voice detection before the model**, so silence and noise never turn into invented sentences.
- **Batch processing of whole folders**, resumable, with text, subtitles (SRT/VTT), word-level JSON
  and TSV as output.

## The result

- **No audio leaves the machine**: the internet is only used to download the model the first time.
- **About 25x real time** on an RTX 5060: an 18 min 35 s Portuguese audiobook in 44 s (see
  [measured performance](#measured-performance)), with automatic CPU fallback when there is no GPU.
- **Punctuated, accented Portuguese**: lowercase/unpunctuated segments in a Portuguese audiobook went
  from 14 of 46 to 0 in the tests.
- **Usable by non-technical people**: drag files onto a `.bat` file, or drop them on the web page.

The command line and the web page are in Portuguese; the options are listed in English below.

## Example

[`exemplos/brascubas-pt-en.mp3`](exemplos/brascubas-pt-en.mp3) has 25 s of reading in Portuguese
followed by a passage in English. The outputs sit next to it:
[`.txt`](exemplos/brascubas-pt-en.txt) and [`.srt`](exemplos/brascubas-pt-en.srt).

![Transcription in the terminal](docs/terminal.png)

![Same file through the web page](docs/site.png)

The old spelling ("diffusa", "connubio") comes from the original 1881 text: Whisper knows the book and
reproduces the period spelling. Names of foreign authors come out wrong ("um ster", "um lamb"); with
`--termos "Sterne, Xavier de Maistre"` the same passage becomes "de um Sterne, de um Lamb ou de um Maistre".

The Portuguese passage is from chapter 1 of *Memórias Póstumas de Brás Cubas* by Machado de Assis, in
the [LibriVox](https://archive.org/details/memoriaspostumas_debrascubas_1912_librivox) recording
(public domain). The English passage was generated with the Windows text-to-speech voice.

## Features

- **Any format** FFmpeg can read: mp3, wav, m4a, ogg/opus (WhatsApp), flac, mp4, mkv, webm…
- **Brazilian Portuguese, English and mixed audio**: the language is detected *per segment*, limited to
  PT/EN. This avoids confusing Portuguese with Spanish/Galician and stops Whisper from *translating*
  the English part of a Portuguese meeting.
- **NVIDIA GPU with automatic CPU fallback** (even if the GPU fails mid-file); when video memory runs
  out, the batch size shrinks on its own.
- **Outputs** `txt` (paragraphs), `srt`/`vtt` (subtitles of up to 2 lines, split at pauses), `json`
  (compatible with Whisper's JSON, with timing and confidence for every word) and `tsv`.
- **Batches of files and folders**, resumable: files already transcribed are skipped, a failing file
  does not stop the others, and outputs are written atomically (never half-written).
- **Custom vocabulary** (`--termos`) for names, acronyms and jargon.
- **Built-in web page** (`transcrever-web`): upload a file in the browser and read the text on the page.

## Installation (Windows)

Requirements: [uv](https://docs.astral.sh/uv/) and, recommended, FFmpeg.

```bash
winget install astral-sh.uv
```

```bash
winget install Gyan.FFmpeg
```

Then double-click **`instalar.bat`**. It detects the GPU, installs the dependencies (including cuBLAS,
without the CUDA Toolkit), downloads the model (~3 GB) and runs the diagnostics.

Equivalent manual install:

```bash
uv sync --extra gpu
```

(without an NVIDIA GPU: `uv sync`). The same commands work on Linux/macOS.

## Usage

**Drag and drop:** drop files or folders onto `transcrever.bat`. Transcripts are saved next to each
audio file.

**Terminal:**

```bash
uv run transcrever reuniao.m4a
```

```bash
uv run transcrever gravacoes/ -r -f txt,srt,json -o transcricoes/
```

```bash
uv run transcrever entrevista.mp3 -i pt --termos "Kubernetes, Itaú, OKR, Ana Luíza"
```

### Main options

| Option | Default | Description |
|---|---|---|
| `-i, --idioma` | `auto` | `auto` detects per segment among `--candidatos`; `pt`/`en` fixes the language (a bit faster). Other Whisper language codes also work. |
| `--candidatos` | `pt,en` | Possible languages in `auto` mode. |
| `-f, --formatos` | `txt,srt` | Any combination of `txt,srt,vtt,json,tsv`, or `todos` (all). |
| `-o, --saida` | audio folder | Output folder. |
| `-r, --recursivo` | — | Include subfolders. |
| `--sobrescrever` | — | Redo files already transcribed. |
| `-m, --modelo` | `auto` | `large-v3` on GPU, `large-v3-turbo` on CPU. Accepts `medium`, `small`, a folder with a CTranslate2 model or a Hugging Face repository. |
| `--modo` | `lote` | `lote` (batch) decodes many segments in parallel and redoes only suspicious ones; `sequencial` uses temperature fallback everywhere (~2x slower). |
| `--termos` | — | Names and terms the model should recognize. |
| `--contexto` | — | Context/style text to guide the model. |
| `--dispositivo` | `auto` | `cuda` or `cpu` to force one. |
| `--sem-vad` / `--vad-limiar` | `0.5` | Turn off or tune the voice detector (lower picks up quieter speech). |
| `--normalizar` | — | Normalize the volume first (very quiet recordings). |
| `--offline` | — | Never go online (the model must already be downloaded). |
| `--diagnostico` | — | Show GPU, libraries, ffmpeg and cached models. |

Full list: `uv run transcrever --help`.

## Web page

Double-click **`iniciar-site.bat`**, or:

```bash
uv run transcrever-web
```

Open http://127.0.0.1:8000, drop an audio or video file and the text appears on the page, in
paragraphs with start times. The page shows real progress (upload, queue, transcription), has a copy
button, and the link (`/#id`) still works after a reload.

The server uses the same engine as the command line (per-segment language detection, segment repair,
hallucination filters), handles one file at a time on the GPU and queues the rest.

- The uploaded file is deleted as soon as the transcription finishes.
- The text stays only in server memory and disappears after `--retencao` minutes (default: 60).
- Nothing is written to disk and no external service is called.

| Option | Default | Description |
|---|---|---|
| `--host` | `127.0.0.1` | This computer only. Use `0.0.0.0` to accept connections from the network or a proxy. |
| `--porta` | `8000` | HTTP port. |
| `--max-mb` | `2048` | Maximum size per file. |
| `--max-fila` | `20` | Maximum files waiting (above that the page asks to try again later). |
| `--retencao` | `60` | Minutes the text stays available once ready. |
| `--abrir` | — | Open the browser on start. |

The model options (`-m`, `--modo`, `--dispositivo`, `--contexto`, `--sem-vad`…) also apply to the
server. Language and terms are chosen by whoever uploads, on the page itself.

### Putting it on a website

The recommended setup is to keep the server listening locally and put an HTTPS reverse proxy in front
of it (Caddy, nginx, Cloudflare Tunnel…). Example with Caddy:

```
transcrever.yourdomain.com {
    reverse_proxy 127.0.0.1:8000
}
```

With nginx, raise the upload limit (`client_max_body_size 2g;`) and the read timeout
(`proxy_read_timeout 300s;`). The page uses relative URLs, so it also works under a subpath (e.g.
`yourdomain.com/transcrever/`, with the trailing slash) and inside an `<iframe>`.

> **Warning:** the server has no login. If it is public, anyone with the address can use your GPU.
> For restricted use, protect the route at the proxy (for example `basic_auth` in Caddy or Cloudflare
> Access).

## How it works

1. **Decoding**: FFmpeg converts any input to 16 kHz mono (with the bundled PyAV decoder as a fallback
   when FFmpeg is not installed).
2. **Voice detection (Silero VAD)**: finds the speech and the real silences, and groups speech into
   windows of up to 30 s without cutting words. Silence and noise never reach the model, which is the
   main cause of "hallucinations".
3. **Language per segment**: each window votes between PT and EN; it only leaves the main language
   with strong evidence (≥ 85% and ≥ 2 s), so short bits like "ok" don't flip it.
4. **Batch transcription** on the GPU, with word-level alignment.
5. **Quality control**: segments with repetitive text (loops) or low confidence are redone with the
   sequential decoder and temperature fallback; segments that come out without punctuation are redone
   with the other decoder; long windows that come back with almost no text (a sign of a window mixing
   two languages, where Whisper drops one of them) are also redone. Typical hallucinated phrases
   ("Legendas pela comunidade Amara.org", "Thank you." over silence…) are removed when the model was
   unsure.
6. **Post-processing**: fixes words "stretched" over pauses using the VAD silences, and re-segments
   into sentences, subtitles and paragraphs.

One detail that matters: in batch mode, Whisper often outputs Portuguese all in lowercase, without
punctuation or accents (14 of 46 segments in one Portuguese audiobook, 7 of 8 in another). A neutral,
well-punctuated prompt in the segment's language fixes it (0 affected segments in the tests) and does
not leak into the transcript.

## Measured performance

RTX 5060 8 GB, large-v3 model in float16:

| File | Batch mode | Sequential mode |
|---|---|---|
| Brazilian Portuguese audiobook, 18 min 35 s | 44 s (25x) | 1 min 49 s (10x) |
| Mixed PT + EN, 1 min 45 s | 6 s (17x) | 8 s (13x) |

On CPU (large-v3 int8) speed is close to real time; `-m large-v3-turbo` (the CPU default) or
`-m small` are much faster.

## Troubleshooting

- **Run `uv run transcrever --diagnostico`** first: it shows whether the GPU and cuBLAS were found and
  which models are cached.
- **Using the CPU despite an NVIDIA GPU**: install with `uv sync --extra gpu` and update the NVIDIA
  driver (CUDA 12.8+ is required for RTX 50 series cards).
- **Wrong names**: use `--termos "First Last, Company"`.
- **Quiet speech skipped**: try `--vad-limiar 0.3` or `--normalizar`; as a last resort, `--sem-vad`.
- **Audio in another language**: a warning appears; use `--idioma es` (or the matching code).
- **Speech that switches language mid-sentence**: the smallest language unit is the window of up to
  30 s; the minority part inside a window may come out in the main language or be left out (in the
  example above, the first English sentence, "Now a short part in English", is missing).
- **Error in one file**: the others continue; the final summary lists the failures and the exit code
  is 1. `-v` shows details.

## Use as a library

```python
from transcritor.engine import Options, Transcriber

transcriber = Transcriber(Options(language="auto", hotwords="Kubernetes, OKR"))
result = transcriber.transcribe_file("reuniao.m4a")
print(result.language, result.text)
for seg in result.segments:
    print(f"{seg.start:7.2f}  {seg.text}")
```

## Tests

```bash
uv run pytest
```

The web API tests use a fake transcriber, without loading the model. End-to-end tests with the real
model (they use the Windows text-to-speech voice):

```bash
TRANSCRITOR_INTEGRACAO=1 uv run pytest tests/test_integracao.py
```

## License

Code under the [MIT](LICENSE) license. The example audio can be used freely: the Portuguese reading is
from LibriVox, in the public domain, and the English passage was generated for this project with the
Windows text-to-speech voice.
