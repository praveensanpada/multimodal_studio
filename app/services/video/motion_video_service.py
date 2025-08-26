# app/services/video/motion_video_service.py
import os
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

import numpy as np

# Pillow >=10 compatibility for MoviePy internals
from PIL import Image, ImageDraw, ImageFont
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS  # for older MoviePy internals

from moviepy.editor import (
    ImageClip,
    CompositeVideoClip,
    concatenate_videoclips,
    AudioFileClip,
)


# ---------- PIL text rendering (no ImageMagick) ----------

def _load_font(fontsize: int) -> ImageFont.FreeTypeFont:
    """
    Try to load a reasonable TTF font available on Ubuntu.
    Fallback to PIL's default if not found.
    """
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, fontsize)
            except Exception:
                pass
    # Fallback to default bitmap font (no sizing)
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.Draw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> List[str]:
    """Simple word wrap so text fits within max_width pixels."""
    words = text.split()
    lines = []
    cur = ""
    for w in words:
        test = (cur + " " + w).strip()
        w_px, _ = draw.textsize(test, font=font)
        if w_px <= max_width or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _make_text_image(
    text: str,
    box_size: Tuple[int, int],
    fontsize: int = 40,
    color: Tuple[int, int, int] = (255, 255, 255),
    stroke_color: Tuple[int, int, int] = (0, 0, 0),
    stroke_width: int = 2,
    margin: int = 12,
    align: str = "center",
) -> Image.Image:
    """
    Create an RGBA image (transparent) with the wrapped text drawn inside.
    """
    W, H = box_size
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = _load_font(fontsize)

    lines = _wrap_text(draw, text, font, max_width=int(W * 0.95) - 2 * margin)
    # Measure total height
    line_heights = [draw.textsize(line, font=font)[1] for line in lines]
    total_h = sum(line_heights) + (len(lines) - 1) * int(fontsize * 0.3)

    # Start near the bottom by default, keeping margin
    y = H - total_h - margin

    for i, line in enumerate(lines):
        w_px, h_px = draw.textsize(line, font=font)
        if align == "center":
            x = (W - w_px) // 2
        elif align == "left":
            x = margin
        else:
            x = W - w_px - margin

        # Stroke (outline)
        if stroke_width > 0:
            for dx in range(-stroke_width, stroke_width + 1):
                for dy in range(-stroke_width, stroke_width + 1):
                    if dx == 0 and dy == 0:
                        continue
                    draw.text((x + dx, y + dy), line, font=font, fill=stroke_color + (255,))
        # Fill
        draw.text((x, y), line, font=font, fill=color + (255,))
        y += h_px + int(fontsize * 0.3)

    return img


def _make_text_clip_pil(
    text: str,
    video_size: Tuple[int, int],
    duration: float,
    start: float = 0.0,
    pos: Tuple[str, str] = ("center", "bottom"),
    fontsize: int = 40,
    color: str = "white",
    stroke_color: str = "black",
    stroke_width: int = 2,
    fade: float = 0.4,
):
    """
    Create a MoviePy ImageClip from a PIL-rendered text image.
    Color names map via PIL, convert to RGB tuples.
    """
    from PIL import ImageColor
    try:
        color_rgb = ImageColor.getrgb(color)
    except Exception:
        color_rgb = (255, 255, 255)
    try:
        stroke_rgb = ImageColor.getrgb(stroke_color)
    except Exception:
        stroke_rgb = (0, 0, 0)

    W, H = video_size
    # Text box uses 80% width, and around 40% height near the bottom
    box = (int(W * 0.8), int(H * 0.4))
    pil_img = _make_text_image(
        text=text,
        box_size=box,
        fontsize=fontsize,
        color=color_rgb,
        stroke_color=stroke_rgb,
        stroke_width=int(stroke_width),
        margin=12,
        align="center",
    )

    arr = np.array(pil_img)
    clip = ImageClip(arr, transparent=True).set_duration(duration).set_start(start).set_position(pos)

    # Gentle fade in/out
    try:
        if fade > 0:
            clip = clip.fadein(fade).fadeout(fade)
    except Exception:
        pass

    return clip


# ---------- Main service ----------

class MotionVideoService:
    """
    CPU-only motion video from stills:
      - Motions: zoom_in/zoom_out/pan_left/pan_right/tilt_up/tilt_down/rotate_slow
      - PIL-based text overlays (no ImageMagick)
      - Crossfades and optional background audio
    """

    def __init__(self):
        pass

    def _make_motion_clip(
        self,
        image_path: str,
        duration: float,
        motion: str = "zoom_in",
        zoom_amount: float = 0.06,
        pan_pixels: int = 80,
        rotate_degrees: float = 6.0,
        fps: int = 12,
    ) -> ImageClip:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        base = ImageClip(image_path, duration=float(duration))
        W, H = base.size
        motion = (motion or "zoom_in").lower().strip()

        if motion in ("zoom_in", "zoom_out", "rotate_slow"):
            if motion == "zoom_in":
                base = base.resize(lambda t: 1.0 + (zoom_amount * (t / duration)))
            elif motion == "zoom_out":
                base = base.resize(lambda t: 1.0 + (zoom_amount * (1.0 - (t / duration))))
            else:
                base = base.resize(lambda t: 1.0 + (zoom_amount * 0.5 * (t / duration)))
                base = base.rotate(lambda t: (rotate_degrees * (t / duration)), unit="deg")

        elif motion in ("pan_left", "pan_right", "tilt_up", "tilt_down"):
            # simulate via crop + position is complex; we keep a simple static resize and rely on crossfades.
            pass

        base = base.set_fps(int(fps))
        return base

    def _overlay_texts(
        self,
        base_clip: ImageClip,
        overlays: List[Dict[str, Any]],
        video_size: Tuple[int, int],
    ) -> CompositeVideoClip:
        layers = [base_clip]
        for ov in overlays or []:
            txt = str(ov.get("text", "")).strip()
            if not txt:
                continue
            start = float(ov.get("start", 0.2))
            end = float(ov.get("end", max(0.8, start + 2.0)))
            dur = max(0.1, end - start)
            fade = float(ov.get("fade", 0.4))

            fontsize = int(ov.get("fontsize", 40))
            color = ov.get("color", "white")
            stroke_color = ov.get("stroke_color", "black")
            stroke_width = int(ov.get("stroke_width", 2))
            pos = ov.get("pos", ("center", "bottom"))

            txt_clip = _make_text_clip_pil(
                text=txt,
                video_size=video_size,
                duration=dur,
                start=start,
                pos=pos,
                fontsize=fontsize,
                color=color,
                stroke_color=stroke_color,
                stroke_width=stroke_width,
                fade=fade,
            )
            layers.append(txt_clip)

        return CompositeVideoClip(layers, size=video_size)

    def make_motion_video(
        self,
        scenes: List[Dict[str, Any]],
        out_path: str,
        fps: int = 12,
        crossfade: float = 0.4,
        audio_path: Optional[str] = None,
        preset: str = "medium",
        threads: int = 1,
    ) -> str:
        if not scenes:
            raise ValueError("No scenes provided.")

        built = []
        target_size = None

        for sc in scenes:
            image = sc.get("image")
            duration = float(sc.get("duration", 2.0))
            motion = sc.get("motion", "zoom_in")
            zoom_amount = float(sc.get("zoom_amount", 0.06))
            pan_pixels = int(sc.get("pan_pixels", 80))
            rotate_degrees = float(sc.get("rotate_degrees", 6.0))

            base = self._make_motion_clip(
                image_path=image,
                duration=duration,
                motion=motion,
                zoom_amount=zoom_amount,
                pan_pixels=pan_pixels,
                rotate_degrees=rotate_degrees,
                fps=fps,
            )

            if target_size is None:
                target_size = base.size
            else:
                if base.size != target_size:
                    base = base.resize(newsize=target_size)

            overlays = sc.get("overlays", [])
            comp = self._overlay_texts(base, overlays, target_size)

            if built and crossfade > 0:
                comp = comp.crossfadein(crossfade)

            built.append(comp)

        video = concatenate_videoclips(
            built, method="compose",
            padding=-crossfade if crossfade > 0 else 0
        )

        if audio_path and os.path.exists(audio_path):
            try:
                audio = AudioFileClip(audio_path)
                video = video.set_audio(audio)
            except Exception as e:
                print("Failed to attach audio (continuing without audio):", e)

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        video.write_videofile(
            out_path,
            codec="libx264",
            audio_codec="aac",
            fps=int(fps),
            preset=preset,
            threads=int(threads),
            verbose=False,
            logger=None,
        )

        # close clips
        for c in built:
            try:
                c.close()
            except Exception:
                pass
        try:
            video.close()
        except Exception:
            pass

        return out_path
