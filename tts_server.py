"""OpenAI-compatible text to speech for Open WebUI: English, Japanese, Vietnamese.

Managed by omarchy-toolbox asi/setup-hermes-voice.yml, run by
hermes-voice-tts.service. A drop-in for Kokoro-FastAPI on the same port, built
on kokoro_speak.py (the Hermes server's TTS, installed next to this file): each
request is split by language, English and Japanese go to Kokoro, Vietnamese to
VieNeu-TTS v3 Turbo (TTS_VI_ENGINE=vieneu, laptop only) or to Piper like on the
VM (Kokoro has no Vietnamese voice), and the runs come back as one WAV.
Open WebUI transcodes it to MP3.

The request's voice picks the English voice when it is a Kokoro a*/b* voice
(the Tutor preset sends af_heart), or the Japanese voice when it is j*
(the "Japanese conversation" preset sends jf_alpha). Models stay loaded after
the first request: about 700 MB, plus about 1.3 GB for VieNeu. VieNeu has no
speed setting, so the request's speed applies to English and Japanese only.

Env: TTS_PORT (8880), TTS_VOICE (af_heart), TTS_JA_VOICE (jf_alpha),
TTS_VI_ENGINE (vieneu or piper), TTS_VI_VOICE (VieNeu preset, Ngọc Huyền),
TTS_VI_MODEL (Piper model, vi_VN-vais1000-medium). VieNeu reads its pinned model
files from HF_HOME; the unit sets HF_HUB_OFFLINE=1 so it never fetches.

Finished audio is cached, so the same text (a cc-speak replay, Open WebUI reading
a reply again) comes back at once instead of being synthesized again. The cache is
WAV files in $XDG_RUNTIME_DIR/hermes-voice-tts, a tmpfs that a reboot empties.
Each entry lives TTS_CACHE_TTL seconds (86400); the oldest go first once the
cache passes TTS_CACHE_MAX_MB (256, it is RAM). The key covers the text, the
voices, the speed and this server's code, so a playbook update never replays
stale audio. Responses carry X-Cache: hit or miss.

Started on first use: hermes-voice-tts.socket holds port 8880 and systemd starts
this server on the first connection (Open WebUI, cc-speak), handing it the
listening socket. Started that way, it exits after TTS_IDLE_EXIT seconds (1800)
with no request, which frees the models; the socket starts it again on the next
one. Run by hand, it binds TTS_PORT itself and never exits on idle.
"""

import hashlib
import io
import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path

import soundfile as sf
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from kokoro_speak import GAP, RATE, Speakers, speak_text

VOICE = os.getenv("TTS_VOICE", "af_heart")
JA_VOICE = os.getenv("TTS_JA_VOICE", "jf_alpha")
VI_ENGINE = os.getenv("TTS_VI_ENGINE", "vieneu")
VI_VOICE = os.getenv("TTS_VI_VOICE", "Ngọc Huyền")
VI_MODEL = os.getenv("TTS_VI_MODEL", "vi_VN-vais1000-medium")
VIENEU_RATE = 48000
EN_VOICES = ["af_heart", "af_bella", "af_nicole", "af_sky", "am_michael", "am_fenrir",
             "bf_emma", "bf_isabella", "bm_george", "bm_fable"]
JA_VOICES = ["jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo"]
CACHE_DIR = Path(os.getenv("XDG_RUNTIME_DIR") or tempfile.gettempdir()) / "hermes-voice-tts"
CACHE_TTL = int(os.getenv("TTS_CACHE_TTL", "86400"))
CACHE_MAX = int(os.getenv("TTS_CACHE_MAX_MB", "256")) * 1024 * 1024
# a change to either file, from a playbook run, starts a fresh set of keys
HERE = Path(__file__).resolve().parent
CODE_VERSION = hashlib.sha256(
    b"".join((HERE / f).read_bytes() for f in ("tts_server.py", "kokoro_speak.py"))
).hexdigest()[:16]

log = logging.getLogger("tts")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
app = FastAPI()

# Idle tracking for the socket-activated server: requests in flight, and when the
# last one ended (all touched on the event loop thread only)
IDLE_EXIT = int(os.getenv("TTS_IDLE_EXIT", "1800"))
_in_flight = 0
_last_request = time.monotonic()


@app.middleware("http")
async def track_activity(request, call_next):
    global _in_flight, _last_request
    _in_flight += 1
    try:
        return await call_next(request)
    finally:
        _in_flight -= 1
        _last_request = time.monotonic()


class LaptopSpeakers(Speakers):
    """kokoro_speak's Speakers, with VieNeu for Vietnamese when TTS_VI_ENGINE=vieneu.

    VieNeu needs about 1.3 GB resident and 0.6 s per second of speech here, too
    much for the VM, so the VM keeps Piper.
    """

    _vieneu = None

    def vi(self, text):
        if VI_ENGINE != "vieneu":
            return super().vi(text)
        import soxr

        if self._vieneu is None:
            from vieneu import Vieneu

            # ONNX on CPU, fp32: the int8 graphs garble audio on CPUs without VNNI
            tts = Vieneu(mode="v3turbo", backend="onnx", precision="fp32")
            if tts.resolve_voice_name(VI_VOICE) is None:
                raise ValueError(f"no VieNeu voice {VI_VOICE!r}")
            self._vieneu = tts
        wav = np.asarray(self._vieneu.infer(text, voice=VI_VOICE), dtype=np.float32).squeeze()
        # each run ends in about 0.3 s of silence, a long pause where it meets English
        loud = np.flatnonzero(np.abs(wav) > 0.01)
        if len(loud) == 0:
            return GAP[:0]
        wav = wav[: loud[-1] + VIENEU_RATE // 20]
        return soxr.resample(wav, VIENEU_RATE, RATE).astype(np.float32)


# one Speakers holds the loaded models; requests take turns using it
speakers = LaptopSpeakers(VOICE, JA_VOICE, VI_MODEL, 1.0)
lock = threading.Lock()


class SpeechRequest(BaseModel):
    input: str
    model: str = "kokoro"
    voice: str = ""
    speed: float = 1.0
    response_format: str = "wav"


def resolve(voice, speed):
    """The English voice, Japanese voice and speed a request ends up with."""
    en, ja = VOICE, JA_VOICE
    if voice[:1] in ("a", "b"):
        en = voice
    elif voice[:1] == "j":
        ja = voice
    return en, ja, round(min(max(speed, 0.5), 2.0), 2)


def cache_path(text, en, ja, speed):
    vi = VI_VOICE if VI_ENGINE == "vieneu" else VI_MODEL
    key = json.dumps([CODE_VERSION, text, en, ja, VI_ENGINE, vi, speed], ensure_ascii=False)
    return CACHE_DIR / (hashlib.sha256(key.encode()).hexdigest() + ".wav")


def cache_get(path):
    try:
        if time.time() - path.stat().st_mtime < CACHE_TTL:
            return path.read_bytes()
    except OSError:
        pass
    return None


def cache_put(path, wav):
    try:
        CACHE_DIR.mkdir(mode=0o700, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=CACHE_DIR, suffix=".part")
        with os.fdopen(fd, "wb") as f:
            f.write(wav)
        os.replace(tmp, path)
        cache_prune()
    except OSError as e:
        log.warning("could not cache audio: %s", e)


def cache_prune():
    """Drop expired entries, then the oldest until the cache fits CACHE_MAX."""
    now = time.time()
    entries = []
    for p in CACHE_DIR.glob("*.wav"):
        try:
            st = p.stat()
        except OSError:
            continue
        if now - st.st_mtime >= CACHE_TTL:
            p.unlink(missing_ok=True)
        else:
            entries.append((st.st_mtime, st.st_size, p))
    total = sum(size for _, size, _ in entries)
    for _, size, p in sorted(entries, key=lambda e: e[0]):
        if total <= CACHE_MAX:
            break
        p.unlink(missing_ok=True)
        total -= size


def synthesize(text, voice, speed):
    """WAV bytes for the text, and whether they came from the cache."""
    en, ja, speed = resolve(voice, speed)
    path = cache_path(text, en, ja, speed)
    wav = cache_get(path)
    if wav is not None:
        return wav, True
    with lock:
        # a request for the same text may have filled it while this one waited
        wav = cache_get(path)
        if wav is not None:
            return wav, True
        speakers.voice, speakers.ja_voice, speakers.speed = en, ja, speed
        audio = speak_text(speakers, text)
    buf = io.BytesIO()
    sf.write(buf, audio, RATE, format="WAV")
    wav = buf.getvalue()
    cache_put(path, wav)
    return wav, False


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/v1/audio/voices")
def voices():
    return {"voices": EN_VOICES + JA_VOICES,
            "vietnamese": VI_VOICE if VI_ENGINE == "vieneu" else VI_MODEL}


@app.post("/v1/audio/speech")
async def speech(req: SpeechRequest):
    if not req.input.strip():
        raise HTTPException(400, "input is empty")
    wav, hit = await run_in_threadpool(synthesize, req.input, req.voice, req.speed)
    return Response(wav, media_type="audio/wav", headers={"X-Cache": "hit" if hit else "miss"})


def exit_when_idle(server):
    """Stop the server once nothing has asked for speech for IDLE_EXIT seconds."""
    while not server.should_exit:
        time.sleep(30)
        if _in_flight == 0 and time.monotonic() - _last_request > IDLE_EXIT:
            log.info("idle for %d s, exiting; the socket starts it again on the next request", IDLE_EXIT)
            server.should_exit = True


def socket_activated():
    """True when systemd handed over the listening socket as fd 3."""
    return os.getenv("LISTEN_FDS") == "1" and os.getenv("LISTEN_PID") == str(os.getpid())


if __name__ == "__main__":
    if CACHE_DIR.is_dir():
        cache_prune()
    if socket_activated():
        config = uvicorn.Config(app, fd=3, log_level="warning")
    else:
        config = uvicorn.Config(app, host="127.0.0.1", port=int(os.getenv("TTS_PORT", "8880")),
                                log_level="warning")
    server = uvicorn.Server(config)
    if socket_activated() and IDLE_EXIT > 0:
        threading.Thread(target=exit_when_idle, args=(server,), daemon=True).start()
    server.run()
