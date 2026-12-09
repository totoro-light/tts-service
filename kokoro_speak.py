"""Hermes command TTS provider: English, Japanese and Vietnamese, one voice note.

Usage: kokoro_speak.py [--ja-voice V] [--vi-model M] INPUT_TEXT_FILE OUTPUT_WAV [VOICE] [SPEED]

Lives in the tts-service repository next to tts_server.py, which imports it.
Deployed by omarchy-toolbox asi/setup-hermes-server.yml on the VM and, on the
laptop, by asi/setup-hermes-voice.yml next to tts_server.py. Model files sit
next to this script. A reply is split into runs by language and each run is
spoken by the engine that knows it:

- English: Kokoro (kokoro-onnx), VOICE (default af_heart)
- Japanese (kana or kanji): Kokoro with a Japanese voice, phonemes from
  misaki's cutlet G2P (MeCab with unidic-lite), which reads kanji properly
  (espeak does not)
- Vietnamese (words with Vietnamese diacritics, plus the plain syllables next
  to them): Piper, as Kokoro has no Vietnamese voice

The runs are joined into one WAV at Kokoro's 24 kHz. As a command, models load
per call and only for the languages present: about 600 MB for Kokoro, 100 MB for
Piper, only while speaking, which suits a small VM better than a resident server.
"""

import argparse
import re
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
RATE = 24000
GAP = np.zeros(int(RATE * 0.12), dtype=np.float32)

# Hiragana, katakana, CJK ideographs, halfwidth katakana, iteration mark.
# Digits inside or right before a Japanese run belong to it ("3時").
_JA_CHAR = "぀-ヿ㐀-䶿一-鿿ｦ-ﾟ々"
_JA_PUNCT = "　-〿！-／：-＠"
_JA_RUN = f"[0-9０-９]*[{_JA_CHAR}][{_JA_CHAR}{_JA_PUNCT}0-9０-９]*"
TOKEN = re.compile(
    rf"(?P<ja>{_JA_RUN})|(?P<word>[^\W_]+(?:['’][^\W_]+)*)|(?P<other>.)", re.S
)

# Letters English never uses; one in a word marks it Vietnamese
VI_MARKED = set(
    "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
)
# A plain syllable that could be Vietnamese ("xin", "anh", "con"): it joins a
# Vietnamese run it touches, unless it is a common English word
VI_SHAPE = re.compile(
    r"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?"
    r"[aeiouy]{1,3}(ch|ng|nh|[cmnpt])?$"
)
EN_WORDS = set(
    """a an the to in on at it i me my by be he no so go do up am him them then
    than that they thing can not but out man men ten team mean each teach main
    chat hot top tip cut hit sit pin sun run ran fun thin king ring sing long
    song young bang hang ma pa hi yo ya yeah oh ok tea see sea bye""".split()
)
# Where a run of one language ends: sentence and clause punctuation
BREAK = set(".,!?;:()[]{}\"“”‘’«»—–…\n")


def word_kind(word):
    w = word.lower()
    if any(c in VI_MARKED for c in w):
        return "vi"
    if w.isdigit():
        return "num"
    if w.isascii() and VI_SHAPE.match(w) and w not in EN_WORDS:
        return "cand"
    return "en"


def split_languages(text):
    """Return [(lang, text)] with lang in en, ja, vi, in reading order."""
    tokens = []  # [kind, text]; kind: ja, vi, cand, num, en, space, punct
    for m in TOKEN.finditer(text):
        if m.group("ja"):
            tokens.append(["ja", m.group()])
        elif m.group("word"):
            tokens.append([word_kind(m.group()), m.group()])
        else:
            tokens.append(["space" if m.group().isspace() else "punct", m.group()])

    # Vietnamese runs: words separated only by spaces or hyphens, at least one
    # of them marked; plain syllables and numbers inside the run join it
    i = 0
    while i < len(tokens):
        if tokens[i][0] not in ("vi", "cand", "num"):
            i += 1
            continue
        j, words = i, []
        while j < len(tokens):
            kind, tok = tokens[j]
            if kind in ("vi", "cand", "num"):
                words.append(j)
            elif not (kind == "space" or (kind == "punct" and tok == "-")):
                break
            j += 1
        if any(tokens[k][0] == "vi" for k in words):
            for k in words:
                tokens[k][0] = "vi"
        else:
            for k in words:
                tokens[k][0] = "en"
        i = j

    # Spaces and punctuation go with the run before them, so a sentence keeps
    # its full stop; a clause break between two runs of one language merges them
    segments = []
    for kind, tok in tokens:
        lang = kind if kind in ("ja", "vi", "en") else None
        if lang is None or (segments and segments[-1][0] == lang):
            if segments:
                segments[-1][1] += tok
            else:
                segments.append(["en", tok])
        else:
            segments.append([lang, tok])
    return [(lang, s.strip()) for lang, s in segments if any(c.isalnum() for c in s)]


def resample(samples, rate):
    if rate == RATE or len(samples) == 0:
        return samples.astype(np.float32)
    n = int(round(len(samples) * RATE / rate))
    x = np.linspace(0, len(samples) - 1, n)
    return np.interp(x, np.arange(len(samples)), samples).astype(np.float32)


class Speakers:
    """Load each engine the first time its language comes up."""

    def __init__(self, voice, ja_voice, vi_model, speed):
        self.voice, self.ja_voice, self.vi_model, self.speed = voice, ja_voice, vi_model, speed
        self._kokoro = self._ja_g2p = self._piper = None

    @property
    def kokoro(self):
        if self._kokoro is None:
            from kokoro_onnx import Kokoro

            self._kokoro = Kokoro(str(HERE / "kokoro-v1.0.int8.onnx"), str(HERE / "voices-v1.0.bin"))
        return self._kokoro

    def en(self, text):
        lang = "en-gb" if self.voice.startswith("b") else "en-us"
        samples, rate = self.kokoro.create(text, voice=self.voice, speed=self.speed, lang=lang)
        return resample(samples, rate)

    def ja(self, text):
        if self._ja_g2p is None:
            # misaki.ja imports pyopenjtalk at the top but the cutlet G2P,
            # the one Kokoro v1.0 was trained on, never calls it; a stub
            # saves a C++ build and a dictionary download
            try:
                import pyopenjtalk  # noqa: F401
            except ImportError:
                sys.modules["pyopenjtalk"] = types.ModuleType("pyopenjtalk")
            from misaki import ja

            self._ja_g2p = ja.JAG2P(unk="")
        phonemes, _ = self._ja_g2p(text)
        if not phonemes.strip():
            return GAP[:0]
        samples, rate = self.kokoro.create(
            phonemes, voice=self.ja_voice, speed=self.speed, is_phonemes=True
        )
        return resample(samples, rate)

    def vi(self, text):
        from piper import PiperVoice, SynthesisConfig

        if self._piper is None:
            self._piper = PiperVoice.load(str(HERE / f"{self.vi_model}.onnx"))
        config = SynthesisConfig(length_scale=1.0 / self.speed)
        chunks = list(self._piper.synthesize(text, syn_config=config))
        if not chunks:
            return GAP[:0]
        samples = np.concatenate([c.audio_float_array for c in chunks])
        return resample(samples, chunks[0].sample_rate)


def speak_text(speak, text):
    """The whole text as one float32 array at RATE, each run in its language."""
    parts = []
    fade = np.linspace(0, 1, int(RATE * 0.01), dtype=np.float32)
    for lang, segment in split_languages(text):
        audio = getattr(speak, lang)(segment)
        if len(audio) > 2 * len(fade):
            # Piper starts at full level on the first sample; a 10 ms fade
            # stops a click where two runs meet
            audio[: len(fade)] *= fade
            audio[-len(fade) :] *= fade[::-1]
            if parts:
                parts.append(GAP)
            parts.append(audio)
    return np.concatenate(parts) if parts else GAP


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ja-voice", default="jf_alpha")
    p.add_argument("--vi-model", default="vi_VN-vais1000-medium")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("voice", nargs="?", default="")
    p.add_argument("speed", nargs="?", default="")
    a = p.parse_args()

    text = Path(a.input).read_text(encoding="utf-8")
    speak = Speakers(a.voice or "af_heart", a.ja_voice, a.vi_model, float(a.speed or 1.0))
    sf.write(a.output, speak_text(speak, text), RATE)


if __name__ == "__main__":
    main()
