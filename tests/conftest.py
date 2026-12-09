import sys
from pathlib import Path

# tts_server.py and kokoro_speak.py sit at the repository root, as deployed
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
