"""Streaming tests that need no models: speak_text is replaced by a fake."""

import asyncio

import numpy as np
import pytest
from fastapi.testclient import TestClient

import tts_server
from kokoro_speak import GAP

SENTENCE = "This sentence is about sixty characters long, give or take. "
LONG = SENTENCE * 20  # about 1200 characters


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Each group comes back as a constant tone, 0.01 louder than the last."""
    monkeypatch.setattr(tts_server, "CACHE_DIR", tmp_path / "cache")
    calls = []

    def speak_text(speakers, text):
        calls.append({"text": text, "in_flight": tts_server._in_flight})
        return np.full(len(text) * 10, 0.01 * len(calls), dtype=np.float32)

    monkeypatch.setattr(tts_server, "speak_text", speak_text)
    return calls


def post(client, text, **body):
    return client.post("/v1/audio/speech", json={"input": text, "voice": "af_heart", **body})


def test_first_group_is_short_and_cut_at_a_sentence_end():
    groups = tts_server.split_groups(LONG)
    assert len(groups[0]) <= tts_server.FIRST_GROUP
    assert all(len(g) <= tts_server.GROUP for g in groups)
    assert all(g.endswith(".") for g in groups)
    assert " ".join(groups) == LONG.strip()


def test_groups_fall_back_to_a_comma_then_a_space():
    clauses = "one clause that runs on and on, " * 10
    first = tts_server.split_groups(clauses)[0]
    assert first.endswith(",") and len(first) <= tts_server.FIRST_GROUP
    words = "word " * 100
    first = tts_server.split_groups(words)[0]
    assert first.endswith("word") and len(first) <= tts_server.FIRST_GROUP


def test_japanese_cuts_at_its_full_stop():
    text = "今日はいい天気ですね。" * 30
    groups = tts_server.split_groups(text)
    assert groups[0].endswith("。") and len(groups[0]) <= tts_server.FIRST_GROUP
    assert "".join(groups) == text


def test_short_or_empty_text():
    assert tts_server.split_groups("  Hello there.  ") == ["Hello there."]
    assert tts_server.split_groups("...") == ["..."]


def test_stream_yields_pcm_in_order_then_caches(fake):
    with TestClient(tts_server.app) as client:
        r = post(client, LONG, response_format="pcm", stream=True)
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/pcm"
    assert r.headers["x-cache"] == "miss"

    samples = np.frombuffer(r.content, dtype="<i2")
    expected = []
    for i, call in enumerate(fake):
        if i:
            expected.append(np.zeros(len(GAP), dtype="<i2"))
        expected.append(np.full(len(call["text"]) * 10, int(0.01 * (i + 1) * 32767), dtype="<i2"))
    assert len(fake) > 2
    assert np.array_equal(samples, np.concatenate(expected))

    # the whole stream is in the cache as WAV, under the key the WAV path uses
    en, ja, speed = tts_server.resolve("af_heart", 1.0)
    path = tts_server.cache_path(LONG, en, ja, speed)
    assert tts_server.wav_to_pcm(path.read_bytes()) == r.content


def test_stream_counts_as_activity_until_the_end(fake):
    with TestClient(tts_server.app) as client:
        post(client, LONG, response_format="pcm", stream=True)
    # groups after the first run after the endpoint returned the response
    assert [c["in_flight"] for c in fake] == [1] * len(fake)
    assert tts_server._in_flight == 0


def test_cache_hit_is_sent_at_once(fake):
    with TestClient(tts_server.app) as client:
        first = post(client, LONG, response_format="pcm", stream=True)
        calls = len(fake)
        pcm = post(client, LONG, response_format="pcm", stream=True)
        wav = post(client, LONG)
    assert len(fake) == calls
    assert pcm.headers["x-cache"] == "hit" and pcm.content == first.content
    assert wav.headers["x-cache"] == "hit" and wav.headers["content-type"] == "audio/wav"
    assert tts_server.wav_to_pcm(wav.content) == first.content


def test_whole_reply_without_stream(fake):
    with TestClient(tts_server.app) as client:
        pcm = post(client, LONG, response_format="pcm")
        other = post(client, LONG + " Again.", response_format="wav", stream=True)
    assert pcm.headers["content-type"] == "audio/pcm" and pcm.headers["x-cache"] == "miss"
    assert other.headers["content-type"] == "audio/wav" and other.content[:4] == b"RIFF"


class LeavingClient:
    """A request whose client hangs up once the first group has been sent."""

    def __init__(self):
        self.checks = 0

    async def is_disconnected(self):
        self.checks += 1
        return self.checks > 1


def test_abandoned_stream_stops_and_is_not_cached(fake):
    path = tts_server.CACHE_DIR / "abandoned.wav"

    async def run():
        gen = tts_server.speak_groups(LeavingClient(), LONG, "af_heart", "jf_alpha", 1.0, path)
        return [chunk async for chunk in gen]

    chunks = asyncio.run(run())
    assert len(chunks) == 1 and len(fake) == 1
    assert not path.exists()


def test_group_limits_grow_to_the_cap():
    words = "word " * 400
    sizes = [len(g) for g in tts_server.split_groups(words)]
    assert sizes[0] <= 160 and 160 < sizes[1] <= 320 and 320 < sizes[2] <= 400
