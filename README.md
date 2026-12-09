# tts-service

Local text to speech server: English and Japanese with Kokoro, Vietnamese with
Piper (or VieNeu-TTS on the laptop). It speaks the OpenAI speech API on
127.0.0.1:8880, a drop-in for Kokoro-FastAPI, for Open WebUI and cc-speak.

- `tts_server.py`: the FastAPI server, with a cache, systemd socket activation
  and an exit when idle.
- `kokoro_speak.py`: the speakers it is built on. Also a command of its own,
  used by the Hermes VM: `python kokoro_speak.py in.txt out.wav [VOICE] [SPEED]`.

Both files stay side by side at the root: the deployer copies them into one
directory that also holds the model files and the venv.

## API

`POST /v1/audio/speech` with JSON:

| field | default | |
|---|---|---|
| `input` | | the text, any mix of English, Japanese and Vietnamese |
| `model` | `kokoro` | ignored |
| `voice` | `TTS_VOICE` | a Kokoro `a*`/`b*` voice sets the English voice, a `j*` voice the Japanese one |
| `speed` | `1.0` | 0.5 to 2.0, English and Japanese only |
| `response_format` | `wav` | `wav` or `pcm` (raw s16le, mono, 24000 Hz, little endian, no header) |
| `stream` | `false` | with `pcm`, send the audio as it is made |

- `stream: false`: the whole reply as one WAV (`audio/wav`) or as raw PCM (`audio/pcm`).
- `stream: true` with `pcm`: a chunked `audio/pcm` response, the same format as
  Kokoro-FastAPI's pcm stream. The text is synthesized in groups cut at sentence
  ends: the first is 160 characters at most, so audio starts within a couple of
  seconds, the rest up to 400. When the client hangs up, synthesis stops at the
  next group.
- `stream: true` with `wav`: the whole WAV, as without `stream`.

Every response carries `X-Cache: hit` or `miss`. Finished audio is cached (a
stream once it was sent in full), so the same text with the same voices and
speed comes back at once, as WAV or PCM.

Also `GET /health` and `GET /v1/audio/voices`.

```sh
curl -s localhost:8880/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello there.", "response_format": "pcm", "stream": true}' \
  | aplay -q -f S16_LE -r 24000 -c 1
```

## Environment

| variable | default | |
|---|---|---|
| `TTS_PORT` | `8880` | port when run by hand (socket activated, systemd owns the port) |
| `TTS_VOICE` | `af_heart` | English voice |
| `TTS_JA_VOICE` | `jf_alpha` | Japanese voice |
| `TTS_VI_ENGINE` | `vieneu` | `vieneu` or `piper` for Vietnamese |
| `TTS_VI_VOICE` | `Ngọc Huyền` | VieNeu preset |
| `TTS_VI_MODEL` | `vi_VN-vais1000-medium` | Piper model |
| `TTS_CACHE_TTL` | `86400` | seconds a cache entry lives |
| `TTS_CACHE_MAX_MB` | `256` | cache size cap (it sits in `$XDG_RUNTIME_DIR/hermes-voice-tts`, RAM) |
| `TTS_IDLE_EXIT` | `1800` | socket activated only: exit after this many seconds with no request |

VieNeu reads its pinned model files from `HF_HOME`; set `HF_HUB_OFFLINE=1` so it never fetches.

## Deployment

omarchy-toolbox `asi/setup-hermes-voice.yml` installs it, pinned to a tag of
this repository, as `hermes-voice-tts.service` behind `hermes-voice-tts.socket`
on port 8880. The socket starts the server on the first connection and the
server exits after `TTS_IDLE_EXIT` seconds idle, which frees the models.

## Running by hand

From a directory holding the model files and a venv with kokoro-onnx, misaki,
piper-tts, fastapi, uvicorn, numpy and soundfile, next to both scripts:

```sh
TTS_PORT=8881 TTS_VI_ENGINE=piper venv/bin/python tts_server.py
```

Run by hand it binds `TTS_PORT` itself and never exits on idle.

## Tests

The tests need no models (synthesis is faked):

```sh
pip install fastapi uvicorn numpy soundfile httpx pytest
pytest
```
