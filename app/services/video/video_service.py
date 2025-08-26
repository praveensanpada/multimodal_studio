# app/services/video/video_service.py

import os
from typing import List, Optional
from pathlib import Path

# --- Pillow >=10 compatibility (MoviePy still uses Image.ANTIALIAS) ---
from PIL import Image
if not hasattr(Image, "ANTIALIAS"):  # Pillow 10+ removed ANTIALIAS
    Image.ANTIALIAS = Image.Resampling.LANCZOS  # safe alias for MoviePy

from moviepy.editor import ImageClip, AudioFileClip, concatenate_videoclips


class VideoService:
    def __init__(self):
        pass

    @staticmethod
    def make_slideshow(
        image_paths: List[str],
        out_path: str,
        seconds_per_image: float = 1.0,
        fps: int = 12,
        ken_burns: bool = True,
        audio_path: Optional[str] = None,
    ):
        """
        Create a simple slideshow video from image paths.

        Args:
            image_paths: ordered list of image file paths.
            out_path: output MP4 path.
            seconds_per_image: duration of each image on screen.
            fps: frames per second for the final video.
            ken_burns: if True, apply a subtle zoom-in effect.
            audio_path: optional WAV file to use as background audio.
        """
        if not image_paths:
            raise ValueError("No images provided to make_slideshow().")

        # Build clips
        clips = []
        for p in image_paths:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Image not found: {p}")
            # MoviePy's ImageClip loads via PIL under the hood (ANTIALIAS patch above keeps it compatible)
            clip = ImageClip(p, duration=float(seconds_per_image))

            if ken_burns:
                # Gentle 5% zoom over the clip duration
                try:
                    clip = clip.resize(lambda t: 1 + 0.05 * t)  # MoviePy handles t in [0, duration]
                except Exception as e:
                    # If dynamic resize ever fails, fall back to a static slight upscale
                    print("Ken Burns resize failed, falling back to static scale:", e)
                    clip = clip.resize(1.02)

            clips.append(clip)

        # Concatenate
        video = concatenate_videoclips(clips, method="compose").set_fps(int(fps))

        # Optional audio
        if audio_path and os.path.exists(audio_path):
            try:
                audio = AudioFileClip(audio_path)
                video = video.set_audio(audio)
            except Exception as e:
                # Non-fatal: still render video without audio
                print("Failed to attach audio (continuing without audio):", e)

        # Ensure output directory exists
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)

        # Write MP4 (CPU-friendly settings)
        # - libx264 for broad compatibility
        # - aac for audio if present
        # - avoid verbose MoviePy logs in Streamlit
        video.write_videofile(
            out_path,
            codec="libx264",
            audio_codec="aac",
            fps=int(fps),
            preset="medium",     # you can try "faster" if CPU is slow
            threads=1,           # keep CPU usage reasonable
            verbose=False,
            logger=None,
        )

        # Close resources explicitly (prevents file handle leaks on some systems)
        for c in clips:
            c.close()
        try:
            video.close()
        except Exception:
            pass

        return out_path
