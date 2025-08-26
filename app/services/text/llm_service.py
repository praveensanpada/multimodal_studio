# app/services/text/llm_service.py
import os
from typing import Union, Optional
from llama_cpp import Llama

CHAT_WRAPPER = """You are a helpful AI assistant.
### Instruction:
{user}
### Response:
"""

class LLMService:
    def __init__(self, model_path: str, n_ctx: int = 4096,
                 n_threads: Union[int, str] = "auto", n_gpu_layers: int = 0):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"LLM GGUF not found: {model_path}")
        n_threads = os.cpu_count() if n_threads == "auto" else int(n_threads)
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def _call(self, prompt: str, max_tokens: int, temperature: float, top_p: float,
              seed: Optional[int] = None) -> str:
        kwargs = dict(
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            echo=False,
        )
        if seed is not None:
            kwargs["seed"] = int(seed)
        out = self.llm(prompt, **kwargs)
        text = out.get("choices", [{}])[0].get("text", "")
        return text.strip()

    def generate(self, prompt: str, max_tokens: int = 512,
                 temperature: float = 0.7, top_p: float = 0.9,
                 seed: int = None) -> str:
        # 1) Try raw prompt
        text = self._call(prompt, max_tokens, temperature, top_p, seed)
        if text:
            return text

        # 2) Retry with a chat-style wrapper (helps chat-tuned TinyLlama)
        wrapped = CHAT_WRAPPER.format(user=prompt.strip())
        text = self._call(wrapped, max_tokens, temperature, top_p, seed)
        if text:
            return text

        # 3) Last resort: add a direct “Answer:” cue
        fallback = prompt.strip() + "\n\nAnswer:"
        text = self._call(fallback, max_tokens, temperature, top_p, seed)
        return text  # may still be empty, but we tried all sensible paths
