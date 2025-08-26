# app/services/music/music_service.py
import os
# --- force CPU so nothing tries to probe CUDA/DCGM ---
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from typing import Optional
from pathlib import Path
import numpy as np
import soundfile as sf

# Mute stderr during import to hide DCGM warnings
import contextlib, io, sys
@contextlib.contextmanager
def _mute_stderr():
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        yield

try:
    with _mute_stderr():
        from audiocraft.models import musicgen
    _HAS_AUDIOCRAFT = True
except Exception:
    _HAS_AUDIOCRAFT = False

class MusicService:
    def __init__(self, model_path: Optional[str] = None, duration_seconds: int = 12):
        self.enabled = _HAS_AUDIOCRAFT
        self.duration = int(duration_seconds)
        self.model = None
        self.model_path = model_path
        if self.enabled:
            try:
                with _mute_stderr():
                    if model_path and os.path.exists(model_path):
                        self.model = musicgen.MusicGen.get_pretrained(model_path, device='cpu')
                    else:
                        self.model = musicgen.MusicGen.get_pretrained('facebook/musicgen-small', device='cpu')
                    self.model.set_generation_params(duration=self.duration)
            except Exception as e:
                print("MusicGen load failed (CPU fallback to silence):", e)
                self.enabled = False

    def generate(self, prompt: str, wav_path: str):
        Path(wav_path).parent.mkdir(parents=True, exist_ok=True)
        if not self.enabled or self.model is None:
            # CPU-safe fallback: write silence so the app keeps working
            sr = 32000
            audio = np.zeros((sr * self.duration,), dtype=np.float32)
            sf.write(wav_path, audio, sr)
            return wav_path, False
        with _mute_stderr():
            wav = self.model.generate([prompt], progress=False)
        arr = wav[0].cpu().numpy().T
        sf.write(wav_path, arr, 32000)
        return wav_path, True
