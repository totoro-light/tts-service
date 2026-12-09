"""OpenAI-compatible text to speech for Open WebUI: English, Japanese, Vietnamese.

Deployed by omarchy-toolbox asi/setup-hermes-voice.yml, run by
hermes-voice-tts.service. A drop-in for Kokoro-FastAPI on the same port, built
on kokoro_speak.py (the Hermes server's TTS, installed next to this file): each
request is split by language, English and Japanese go to Kokoro, Vietnamese to
VieNeu-TTS v3 Turbo (TTS_VI_ENGINE=vieneu, laptop only) or to Piper like on the
VM (Kokoro has no Vietnamese voice), and the runs come back as one WAV.
Open WebUI transcodes it to MP3.

Streaming: a request with "stream": true and "response_format": "pcm" gets raw
s16le mono 24 kHz audio (no header, the same as Kokoro-FastAPI's pcm stream)
sent as it is made. The text is cut into groups at sentence ends: a short first
group (FIRST_GROUP characters at most) so speech starts within a couple of
seconds, then longer ones, up to GROUP characters. Synthesis runs about 4x faster
than real time, so each group is ready before the one before it has finished
playing. A client that hangs up stops the synthesis at the next group. Without
"stream", "pcm" returns the whole reply as raw PCM and "wav" (the default) as
one WAV; "stream" with "wav" returns the whole WAV too.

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
stale audio. Responses carry X-Cache: hit or miss. A stream is cached once it
has been sent in full, under the same key, so a replay or Open WebUI reading the
same reply needs no synthesis; a stream the client abandoned is not.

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
import re
import tempfile
import threading
import time
from pathlib import Path

import soundfile as sf
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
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


class TrackActivity:
    """Count a request as in flight until its last byte is sent.

    A plain ASGI middleware, not @app.middleware("http"): there call_next returns
    as soon as a StreamingResponse starts, so a reading that streams for minutes
    would look idle and exit_when_idle could stop the server in the middle of it.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        global _in_flight, _last_request
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        _in_flight += 1
        try:
            await self.app(scope, receive, send)
        finally:
            _in_flight -= 1
            _last_request = time.monotonic()


app.add_middleware(TrackActivity)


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
    response_format: str = "wav"  # or pcm; anything else gets WAV, as before
    stream: bool = False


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


# Streaming: the first group is short so the first audio comes fast, the rest
# are longer so there are fewer joins. Each limit is at most twice the last
# (160, 320, then 400): the next group must be made while the one before it
# plays, and the short first group gives the least time for that, so the second
# one stays small enough for a busy machine. A group ends at a sentence end if
# one fits, else at a clause break, else at a space; one found in the first
# quarter of the limit is passed over for a later, lesser break, so groups stay
# long.
FIRST_GROUP = 160
GROUP = 400
CUTS = [
    re.compile(r"[.!?\u2026]+[\"')\]\u201d\u2019\u00bb]*\s+|[\u3002\uff01\uff1f\n]+\s*"),
    re.compile(r"[,;:\u2013\u2014]\s+|[\u3001\uff0c\uff1b\uff1a]\s*"),
    re.compile(r"\s+"),
]


def split_groups(text, first=FIRST_GROUP, size=GROUP):
    """The text cut into groups to synthesize one at a time, in order."""
    groups = []
    rest = text.strip()
    limit = first
    while rest:
        cut = len(rest)
        if cut > limit:
            window = rest[: limit + 1]
            cut = limit
            for pattern in CUTS:
                ends = [m.end() for m in pattern.finditer(window) if m.end() > limit // 4]
                if ends:
                    cut = ends[-1]
                    break
        group, rest = rest[:cut].strip(), rest[cut:].lstrip()
        # punctuation alone has nothing to say
        if any(c.isalnum() for c in group):
            groups.append(group)
        limit = min(size, limit * 2)
    # speak_text answers such a text with a short silence; keep that
    return groups or [text.strip()]


def to_pcm(audio):
    """float32 samples as s16le bytes, what a pcm response carries."""
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def pcm_to_wav(pcm):
    buf = io.BytesIO()
    sf.write(buf, np.frombuffer(pcm, dtype="<i2"), RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def wav_to_pcm(wav):
    samples, _ = sf.read(io.BytesIO(wav), dtype="int16")
    return samples.astype("<i2").tobytes()


# the pause between two groups, as kokoro_speak puts between two runs; each
# group starts and ends with speak_text's 10 ms fade, so the joins never click
GAP_PCM = to_pcm(GAP)


def speak_group(text, en, ja, speed):
    """One group's audio as PCM.

    The model lock is held for this group only, so a long reading lets another
    request (Open WebUI) in between two of its groups instead of making it wait
    a minute. Each request may ask for other voices or speed, so they are set
    under the lock every time.
    """
    with lock:
        speakers.voice, speakers.ja_voice, speakers.speed = en, ja, speed
        audio = speak_text(speakers, text)
    return to_pcm(audio)


async def speak_groups(request, text, en, ja, speed, path):
    """Yield the text's audio as PCM, group by group, then cache the whole.

    An async generator that runs each group in the thread pool, so the client is
    checked between groups: once it has hung up, no further group is started.
    Starlette also cancels the generator when it sees the disconnect; that only
    takes effect when the running group's thread returns, at the same boundary.
    Either way the code after the loop never runs, so an abandoned stream is
    never cached.
    """
    start = time.monotonic()
    groups = split_groups(text)
    sent = []
    for i, group in enumerate(groups):
        if await request.is_disconnected():
            log.info("client left, stopped after %d of %d groups", i, len(groups))
            return
        pcm = await run_in_threadpool(speak_group, group, en, ja, speed)
        if i:
            pcm = GAP_PCM + pcm
        sent.append(pcm)
        yield pcm
    pcm = b"".join(sent)
    log.info("spoke %d characters in %d groups: %.1f s of audio in %.1f s",
             len(text), len(groups), len(pcm) / 2 / RATE, time.monotonic() - start)
    await run_in_threadpool(lambda: cache_put(path, pcm_to_wav(pcm)))


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/v1/audio/voices")
def voices():
    return {"voices": EN_VOICES + JA_VOICES,
            "vietnamese": VI_VOICE if VI_ENGINE == "vieneu" else VI_MODEL}


@app.post("/v1/audio/speech")
async def speech(req: SpeechRequest, request: Request):
    if not req.input.strip():
        raise HTTPException(400, "input is empty")
    pcm_out = req.response_format == "pcm"
    media_type = "audio/pcm" if pcm_out else "audio/wav"
    en, ja, speed = resolve(req.voice, req.speed)
    path = cache_path(req.input, en, ja, speed)

    wav = await run_in_threadpool(cache_get, path)
    if wav is not None:
        # all of it at once, streamed or not: there is nothing to wait for
        body = await run_in_threadpool(wav_to_pcm, wav) if pcm_out else wav
        return Response(body, media_type=media_type, headers={"X-Cache": "hit"})

    chunks = speak_groups(request, req.input, en, ja, speed, path)
    if req.stream and pcm_out:
        return StreamingResponse(chunks, media_type=media_type, headers={"X-Cache": "miss"})
    # the same groups, sent once all are done: Open WebUI never streams
    pcm = b"".join([chunk async for chunk in chunks])
    if await request.is_disconnected():
        return Response(status_code=499)  # no one is left to answer
    body = pcm if pcm_out else await run_in_threadpool(pcm_to_wav, pcm)
    return Response(body, media_type=media_type, headers={"X-Cache": "miss"})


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
