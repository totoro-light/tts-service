# tts-service

Local text to speech server: English and Japanese with Kokoro, Vietnamese with
Piper (or VieNeu-TTS on the laptop). It answers the OpenAI speech API on
127.0.0.1:8880, a drop-in for Kokoro-FastAPI, so Open WebUI and cc-speak can use it.

- `tts_server.py`: the FastAPI server (cache, systemd socket activation, idle exit).
- `kokoro_speak.py`: the speakers it is built on. Also a command on its own, used
  by the Hermes VM: `python kokoro_speak.py in.txt out.wav [VOICE] [SPEED]`.

Moved from omarchy-toolbox, which deploys it with `asi/setup-hermes-voice.yml`.
