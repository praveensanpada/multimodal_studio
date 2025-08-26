import os, torch
from typing import Optional
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler, LCMScheduler
from PIL import Image

class SDService:
    def __init__(self, sd15_path: str, lcm_lora_path: Optional[str] = None):
        if not os.path.exists(sd15_path):
            raise FileNotFoundError(f"SD1.5 path not found: {sd15_path}")
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.pipe = StableDiffusionPipeline.from_pretrained(
            sd15_path,
            torch_dtype=torch.float32,
            local_files_only=True,
            safety_checker=None,
        )
        self.pipe = self.pipe.to("cpu")
        self.has_lcm = False
        if lcm_lora_path and os.path.exists(lcm_lora_path):
            try:
                self.pipe.scheduler = LCMScheduler.from_config(self.pipe.scheduler.config)
                self.pipe.load_lora_weights(lcm_lora_path)
                self.pipe.fuse_lora()
                self.has_lcm = True
            except Exception as e:
                print("LCM load failed:", e)
                self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        else:
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)

    def generate(self, prompt: str, steps: int = 6, guidance_scale: float = 2.5,
                 width: int = 512, height: int = 512, seed: int = None) -> Image.Image:
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator = generator.manual_seed(seed)
        image = self.pipe(
            prompt=prompt,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            width=int(width),
            height=int(height),
            generator=generator,
        ).images[0]
        return image
