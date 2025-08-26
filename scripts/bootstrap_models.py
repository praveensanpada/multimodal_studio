"""
Optional helper to download models.
- Some repos (like SD1.5) require license acceptance on Hugging Face first.
"""
import os
from huggingface_hub import snapshot_download

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODELS = os.path.join(BASE, 'models')
os.makedirs(MODELS, exist_ok=True)

print("Downloading TinyLlama GGUF (Q4_K_M)…")
snapshot_download(
    repo_id="TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
    local_dir=os.path.join(MODELS, "llm"),
    allow_patterns=["*Q4_K_M.gguf"]
)

print("Downloading (optional) LCM-LoRA for SD1.5…")
snapshot_download(
    repo_id="latent-consistency/lcm-lora-sdv1-5",
    local_dir=os.path.join(MODELS, "stable_diffusion", "lcm-lora-sd15")
)

print("NOTE: For SD1.5 you must accept the license, then download separately:")
print("  runwayml/stable-diffusion-v1-5  →  models/stable_diffusion/sd15/")

print("Downloading MusicGen small (optional)…")
snapshot_download(
    repo_id="facebook/musicgen-small",
    local_dir=os.path.join(MODELS, "musicgen", "musicgen-small")
)

print("Done.")
