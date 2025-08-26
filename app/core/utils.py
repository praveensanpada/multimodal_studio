import os, time, json, random, string
from pathlib import Path

TS_FMT = "%Y%m%d_%H%M%S"

def ensure_dirs(base_out: str):
    for sub in ["text", "images", "audio", "music", "video"]:
        Path(base_out, sub).mkdir(parents=True, exist_ok=True)

def ts():
    return time.strftime(TS_FMT)

def rand_seed():
    return random.randint(1, 2**31 - 1)

def safe_name(prefix: str, ext: str) -> str:
    tag = ts() + "_" + "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
    return f"{prefix}_{tag}.{ext}"

def save_json(path: str, payload: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
