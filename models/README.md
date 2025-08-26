# Models

Place files locally here so everything runs offline.

## LLM (GGUF for llama.cpp)
- TinyLlama 1.1B Chat (fast on CPU), e.g. `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF`
- Use a quantized file: `*Q4_K_M.gguf`
- Path example:
  models/llm/TinyLlama-1.1B-Chat-v1.0.Q4_K_M.gguf

## Stable Diffusion 1.5 (Diffusers format)
- Repo: `runwayml/stable-diffusion-v1-5` (license acceptance required)
- Place the diffusers folder at:
  models/stable_diffusion/sd15/

Optional: LCM-LoRA:
- Repo: `latent-consistency/lcm-lora-sdv1-5`
- Path:
  models/stable_diffusion/lcm-lora-sd15/

## TTS
- Default: pyttsx3 (system voices)
- Optional Piper ONNX voice → put in models/tts/, set `PIPER_MODEL_PATH` in `.env`.

## MusicGen
- Repo: `facebook/musicgen-small`
- Path: models/musicgen/musicgen-small/
