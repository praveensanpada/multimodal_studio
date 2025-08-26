# app/services/tts/tts_service.py
from typing import Optional
from pathlib import Path
import subprocess
import shlex

try:
    import pyttsx3
except Exception:
    pyttsx3 = None

class TTSService:
    def __init__(self, engine: str = "pyttsx3", piper_model: Optional[str] = None):
        self.engine_name = engine
        self.piper_model = piper_model
        self.engine = None
        # Try pyttsx3 init; if it fails (e.g., missing libespeak), we’ll use espeak-ng CLI fallback.
        if self.engine_name.lower() == "pyttsx3" and pyttsx3 is not None:
            try:
                self.engine = pyttsx3.init()
                self.engine.setProperty('rate', 180)
            except Exception as e:
                # Leave self.engine = None and fall back at synthesize()
                print("pyttsx3 init failed, will fall back to espeak-ng:", e)

    def list_voices(self):
        if self.engine:
            return [v.name for v in self.engine.getProperty('voices')]
        # Fallback: we don’t enumerate espeak voices here; return a placeholder
        return ["(system default)"]

    def _synthesize_with_espeak(self, text: str, wav_path: str, voice_name: Optional[str] = None):
        """
        Fallback path using espeak-ng CLI:
          espeak-ng -w <wav> "<text>"
        """
        cmd = f'espeak-ng -w {shlex.quote(wav_path)} {shlex.quote(text)}'
        # If you want a specific voice, append: -v en-us  (voice names vary by install)
        if voice_name and voice_name != "(system default)":
            cmd = f'espeak-ng -v {shlex.quote(voice_name)} -w {shlex.quote(wav_path)} {shlex.quote(text)}'
        try:
            subprocess.run(cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"espeak-ng failed: {e.stderr.decode('utf-8', 'ignore')}")

    def synthesize(self, text: str, wav_path: str, voice_name: Optional[str] = None):
        Path(wav_path).parent.mkdir(parents=True, exist_ok=True)
        # Preferred: pyttsx3 (offline, uses libespeak)
        if self.engine is not None:
            try:
                if voice_name and voice_name != "(system default)":
                    for v in self.engine.getProperty('voices'):
                        if v.name == voice_name:
                            self.engine.setProperty('voice', v.id)
                            break
                self.engine.save_to_file(text, wav_path)
                self.engine.runAndWait()
                return wav_path
            except Exception as e:
                print("pyttsx3 synth failed, falling back to espeak-ng:", e)
        # Fallback: espeak-ng CLI
        self._synthesize_with_espeak(text, wav_path, voice_name=voice_name)
        return wav_path
