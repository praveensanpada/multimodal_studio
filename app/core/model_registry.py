import os
import yaml
from dataclasses import dataclass
from dotenv import load_dotenv
from typing import Optional, Union

load_dotenv()

@dataclass
class LLMConfig:
    path: str
    n_ctx: int = 4096
    n_threads: Union[str, int] = "auto"
    n_gpu_layers: int = 0

@dataclass
class SDConfig:
    sd15_path: str
    lcm_lora_path: Optional[str] = None
    height: int = 512
    width: int = 512
    steps: int = 6
    guidance_scale: float = 2.5

@dataclass
class TTSConfig:
    engine: str = "pyttsx3"
    piper_model: Optional[str] = None

@dataclass
class MusicConfig:
    provider: str = "audiocraft"
    path: Optional[str] = None
    duration_seconds: int = 12

@dataclass
class AppConfig:
    llm: LLMConfig
    sd: SDConfig
    tts: TTSConfig
    music: MusicConfig
    output_dir: str

def _expand_env(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    return os.path.expandvars(value)

def load_config(models_yaml: str = "configs/models.yaml") -> AppConfig:
    with open(models_yaml, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    llm = raw.get("llm", {})
    image = raw.get("image", {})
    tts = raw.get("tts", {})
    music = raw.get("music", {})

    llm_cfg = LLMConfig(
        path=_expand_env(llm.get("path")),
        n_ctx=int(llm.get("params", {}).get("n_ctx", 4096)),
        n_threads=llm.get("params", {}).get("n_threads", "auto"),
        n_gpu_layers=int(llm.get("params", {}).get("n_gpu_layers", 0)),
    )

    sd_cfg = SDConfig(
        sd15_path=_expand_env(image.get("sd15_path")),
        lcm_lora_path=_expand_env(image.get("lcm_lora_path")),
        height=int(image.get("height", 512)),
        width=int(image.get("width", 512)),
        steps=int(image.get("steps", 6)),
        guidance_scale=float(image.get("guidance_scale", 2.5)),
    )

    tts_cfg = TTSConfig(
        engine=str(tts.get("engine", "pyttsx3")),
        piper_model=_expand_env(tts.get("piper_model")),
    )

    music_cfg = MusicConfig(
        provider=str(music.get("provider", "audiocraft")),
        path=_expand_env(music.get("path")),
        duration_seconds=int(music.get("duration_seconds", 12)),
    )

    output_dir = os.getenv("OUTPUT_DIR", "outputs")

    return AppConfig(llm=llm_cfg, sd=sd_cfg, tts=tts_cfg, music=music_cfg, output_dir=output_dir)
