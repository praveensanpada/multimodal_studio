# --- make "app" importable regardless of CWD ---
import sys, pathlib
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
# -----------------------------------------------

import os, glob
import streamlit as st
from dotenv import load_dotenv

from app.core.model_registry import load_config
from app.core.utils import ensure_dirs, safe_name, save_json, rand_seed
from app.services.text.llm_service import LLMService
from app.services.image.sd_service import SDService
from app.services.tts.tts_service import TTSService
from app.services.music.music_service import MusicService
from app.services.video.video_service import VideoService
from app.services.video.motion_video_service import MotionVideoService

st.set_page_config(page_title="Multi-Modal Studio (CPU)", layout="wide")
load_dotenv()
CFG = load_config()
ensure_dirs(CFG.output_dir)

_ST = {"llm": None, "sd": None, "tts": None, "music": None, "video": VideoService(), "motion": MotionVideoService()}

with st.sidebar:
    st.title("⚙️ Settings")
    st.caption("All models run fully local on CPU.")
    st.markdown(f"**LLM GGUF**: `{CFG.llm.path}`")
    st.markdown(f"**SD1.5**: `{CFG.sd.sd15_path}`")
    if CFG.sd.lcm_lora_path:
        st.markdown(f"**LCM-LoRA**: `{CFG.sd.lcm_lora_path}`")
    st.markdown(f"**MusicGen**: `{CFG.music.path or 'cache'}`")
    st.markdown(f"**Outputs**: `{CFG.output_dir}`")
    st.divider()
    st.info("Tip: keep images ≤512px, music ≤12s, slideshows ≤10s at 12fps.")

TAB_TEXT, TAB_IMAGE, TAB_TTS, TAB_MUSIC, TAB_VIDEO, TAB_MOTION = st.tabs(
    ["🧠 Text", "🖼️ Image", "🔊 TTS", "🎵 Music", "🎬 Video", "🎥 Motion Video"]
)

# --- TEXT ---
with TAB_TEXT:
    st.header("🧠 Local LLM (GGUF)")
    prompt = st.text_area(
        "Prompt", "Write a 4-line poem about the monsoon in Mumbai.", height=140
    )
    colA, colB, colC = st.columns(3)
    with colA:
        max_tokens = st.slider("Max tokens", 32, 1024, 256, 32)
    with colB:
        temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.05)
    with colC:
        top_p = st.slider("Top-p", 0.1, 1.0, 0.9, 0.05)

    if st.button("Generate Text", type="primary"):
        if not os.path.exists(CFG.llm.path):
            st.error(
                f"LLM file not found at: {CFG.llm.path}. "
                f"Edit .env (LLM_GGUF_PATH) or place a GGUF there."
            )
        else:
            if _ST["llm"] is None:
                _ST["llm"] = LLMService(
                    model_path=CFG.llm.path,
                    n_ctx=CFG.llm.n_ctx,
                    n_threads=CFG.llm.n_threads,
                    n_gpu_layers=CFG.llm.n_gpu_layers,
                )
            with st.spinner("Thinking on CPU…"):
                out = _ST["llm"].generate(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=rand_seed(),
                )

            if not out.strip():
                st.warning(
                    "⚠️ The model returned an empty response.\n\n"
                    "- Try a clearer or longer prompt.\n"
                    "- Increase `max_tokens` above 128.\n"
                    "- Use an instruction style (e.g. *'Explain in 5 bullet points...'*)"
                )
            else:
                st.success("Done ✅")
                st.code(out)
                meta = {
                    "prompt": prompt,
                    "params": {
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "top_p": top_p,
                    },
                }
                name = safe_name("text", "txt")
                path = os.path.join(CFG.output_dir, "text", name)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(out)
                save_json(path + ".json", meta)
                st.caption(f"Saved: {path}")

# --- IMAGE ---
with TAB_IMAGE:
    st.header("🖼️ Stable Diffusion (SD1.5, CPU)")
    iprompt = st.text_area(
        "Prompt",
        "A cinematic portrait of a Bengal tiger in monsoon rain, ultra detailed, 35mm.",
        height=120,
    )
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        steps = st.slider("Steps", 4, 30, CFG.sd.steps)
    with col2:
        guidance = st.slider("CFG", 1.0, 10.0, CFG.sd.guidance_scale, 0.5)
    with col3:
        width = st.selectbox("Width", [384, 448, 512, 640, 768], index=2)
    with col4:
        height = st.selectbox("Height", [384, 448, 512, 640, 768], index=2)

    if st.button("Generate Image", type="primary"):
        if _ST["sd"] is None:
            try:
                _ST["sd"] = SDService(CFG.sd.sd15_path, CFG.sd.lcm_lora_path)
            except FileNotFoundError as e:
                st.error(str(e))
        if _ST["sd"] is not None:
            with st.spinner("Rendering on CPU…"):
                img = _ST["sd"].generate(
                    iprompt,
                    steps=steps,
                    guidance_scale=guidance,
                    width=width,
                    height=height,
                    seed=rand_seed(),
                )
            st.success("Done ✅")
            st.image(img, caption="Result", use_column_width=True)
            name = safe_name("image", "png")
            path = os.path.join(CFG.output_dir, "images", name)
            img.save(path)
            meta = {
                "prompt": iprompt,
                "params": {
                    "steps": steps,
                    "guidance": guidance,
                    "width": width,
                    "height": height,
                },
            }
            save_json(path + ".json", meta)
            st.caption(f"Saved: {path}")

# --- TTS ---
with TAB_TTS:
    st.header("🔊 Text-to-Speech (Offline)")
    ttext = st.text_area(
        "Text", "Welcome to the CPU-only multi-modal studio!", height=100
    )
    voice = st.selectbox("Voice", options=["(system default)"])
    if st.button("Synthesize Speech", type="primary"):
        if _ST["tts"] is None:
            _ST["tts"] = TTSService(
                engine=CFG.tts.engine, piper_model=CFG.tts.piper_model
            )
        name = safe_name("tts", "wav")
        path = os.path.join(CFG.output_dir, "audio", name)
        with st.spinner("Synthesizing on CPU…"):
            _ST["tts"].synthesize(
                ttext, path, voice_name=None if voice == "(system default)" else voice
            )
        st.success("Done ✅")
        st.audio(path)
        save_json(path + ".json", {"text": ttext, "voice": voice})
        st.caption(f"Saved: {path}")

# --- MUSIC ---
with TAB_MUSIC:
    st.header("🎵 Music Generation (MusicGen, CPU)")
    if _ST["music"] is None:
        _ST["music"] = MusicService(
            model_path=CFG.music.path, duration_seconds=CFG.music.duration_seconds
        )
    if not _ST["music"].enabled:
        st.warning(
            "⚠️ MusicGen not available (install 'audiocraft' and download weights)."
        )
    mprompt = st.text_area(
        "Prompt", "warm ambient pads with gentle rain texture, relaxing, minimal"
    )
    duration = st.slider("Duration (s)", 4, 20, CFG.music.duration_seconds)
    if st.button("Generate Music", type="primary"):
        name = safe_name("music", "wav")
        path = os.path.join(CFG.output_dir, "music", name)
        with st.spinner("Composing on CPU…"):
            _ST["music"].duration = duration
            wav, ok = _ST["music"].generate(mprompt, path)
        st.success("Done ✅")
        st.audio(path)
        save_json(path + ".json", {"prompt": mprompt, "duration": duration, "ok": ok})
        st.caption(f"Saved: {path}")

# --- VIDEO ---
with TAB_VIDEO:
    st.header("🎬 Slideshow Composer (CPU)")
    imgs = sorted(glob.glob(os.path.join(CFG.output_dir, "images", "*.png"))) + sorted(
        glob.glob(os.path.join(CFG.output_dir, "images", "*.jpg"))
    )
    mus = sorted(glob.glob(os.path.join(CFG.output_dir, "music", "*.wav"))) + sorted(
        glob.glob(os.path.join(CFG.output_dir, "audio", "*.wav"))
    )
    sel_imgs = st.multiselect(
        "Choose images (order matters)",
        imgs,
        default=imgs[-4:] if len(imgs) >= 4 else imgs,
    )
    bg_audio = st.selectbox("Background audio (optional)", options=["(none)"] + mus)
    seconds_per_image = st.slider("Seconds per image", 0.5, 3.0, 1.0, 0.1)
    fps = st.slider("FPS", 8, 24, 12)
    if st.button("Render Video", type="primary"):
        if not sel_imgs:
            st.error("Select at least one image.")
        else:
            name = safe_name("video", "mp4")
            path = os.path.join(CFG.output_dir, "video", name)
            from app.services.video.video_service import VideoService

            with st.spinner("Rendering MP4 on CPU…"):
                _ST["video"].make_slideshow(
                    sel_imgs,
                    path,
                    seconds_per_image=seconds_per_image,
                    fps=fps,
                    ken_burns=True,
                    audio_path=None if bg_audio == "(none)" else bg_audio,
                )
            st.success("Done ✅")
            st.video(path)
            save_json(
                path + ".json",
                {
                    "images": sel_imgs,
                    "audio": None if bg_audio == "(none)" else bg_audio,
                    "sec_per_img": seconds_per_image,
                    "fps": fps,
                },
            )

# --- MOTION VIDEO ---
with TAB_MOTION:
    st.header("🎥 Motion Video (CPU)")
    imgs = sorted(glob.glob(os.path.join(CFG.output_dir, "images", "*.png"))) + sorted(
        glob.glob(os.path.join(CFG.output_dir, "images", "*.jpg"))
    )
    if not imgs:
        st.info("Generate some images first (Image tab), then come back here.")
    else:
        sel = st.multiselect(
            "Choose images in order (2–8 recommended)",
            imgs,
            default=imgs[-3:] if len(imgs) >= 3 else imgs,
            key="mv_sel_imgs",
        )
        colA, colB, colC = st.columns(3)
        with colA:
            motion = st.selectbox(
                "Motion preset",
                ["zoom_in", "zoom_out", "pan_left", "pan_right", "tilt_up", "tilt_down", "rotate_slow"],
                key="mv_motion",
            )
        with colB:
            seconds = st.slider("Seconds per scene", 1.0, 5.0, 2.0, 0.5, key="mv_seconds")
        with colC:
            crossfade = st.slider("Crossfade (s)", 0.0, 1.0, 0.4, 0.1, key="mv_crossfade")
        fps = st.slider("FPS", 8, 24, 12, key="mv_fps")
        add_caption = st.checkbox("Add simple caption", value=True, key="mv_add_caption")
        caption_text = st.text_input("Caption text", "My Motion Video", key="mv_caption_text") if add_caption else ""

        bg_audio = st.selectbox(
            "Background audio (optional)",
            ["(none)"] + sorted(
                glob.glob(os.path.join(CFG.output_dir, "music", "*.wav")) +
                glob.glob(os.path.join(CFG.output_dir, "audio", "*.wav"))
            ),
            key="mv_bg_audio",
        )

        if st.button("Render Motion Video", type="primary", key="mv_render_btn"):
            if not sel:
                st.error("Select at least one image.")
            else:
                # Build scenes list
                scenes = []
                for i, p in enumerate(sel):
                    overlays = []
                    if add_caption and caption_text.strip():
                        overlays.append({
                            "text": caption_text.strip(),
                            "start": 0.2,
                            "end": max(0.2, float(seconds) - 0.2),
                            "pos": ("center", "bottom"),
                            "fontsize": 42,
                            "fade": 0.3,
                        })
                    scenes.append({
                        "image": p,
                        "duration": float(seconds),
                        "motion": motion,
                        "overlays": overlays,
                    })

                name = safe_name("motion", "mp4")
                path = os.path.join(CFG.output_dir, "video", name)
                with st.spinner("Rendering motion video on CPU…"):
                    _ST["motion"].make_motion_video(
                        scenes=scenes,
                        out_path=path,
                        fps=int(fps),
                        crossfade=float(crossfade),
                        audio_path=None if bg_audio == "(none)" else bg_audio,
                        preset="medium",
                        threads=1,
                    )
                st.success("Done ✅")
                st.video(path)
                save_json(
                    path + ".json",
                    {
                        "scenes": scenes,
                        "fps": int(fps),
                        "crossfade": float(crossfade),
                        "audio": None if bg_audio == "(none)" else bg_audio,
                    },
                )
                st.caption(f"Saved: {path}")

# # --- MOTION VIDEO ---
# with TAB_MOTION:
#     st.header("🎥 Motion Video (CPU)")
#     imgs = sorted(glob.glob(os.path.join(CFG.output_dir, "images", "*.png"))) + sorted(
#         glob.glob(os.path.join(CFG.output_dir, "images", "*.jpg"))
#     )
#     if not imgs:
#         st.info("Generate some images first (Image tab), then come back here.")
#     else:
#         sel = st.multiselect("Choose images in order (2–8 recommended)", imgs, default=imgs[-3:] if len(imgs) >= 3 else imgs)
#         colA, colB, colC = st.columns(3)
#         with colA:
#             motion = st.selectbox("Motion preset", ["zoom_in", "zoom_out", "pan_left", "pan_right", "tilt_up", "tilt_down", "rotate_slow"])
#         with colB:
#             seconds = st.slider("Seconds per scene", 1.0, 5.0, 2.0, 0.5)
#         with colC:
#             crossfade = st.slider("Crossfade (s)", 0.0, 1.0, 0.4, 0.1)
#         fps = st.slider("FPS", 8, 24, 12)
#         add_caption = st.checkbox("Add simple caption", value=True)
#         caption_text = st.text_input("Caption text", "My Motion Video") if add_caption else ""

#         bg_audio = st.selectbox(
#             "Background audio (optional)",
#             ["(none)"] + sorted(
#                 glob.glob(os.path.join(CFG.output_dir, "music", "*.wav")) +
#                 glob.glob(os.path.join(CFG.output_dir, "audio", "*.wav"))
#             )
#         )

#         if st.button("Render Motion Video", type="primary"):
#             if not sel:
#                 st.error("Select at least one image.")
#             else:
#                 # Build scenes list
#                 scenes = []
#                 for i, p in enumerate(sel):
#                     overlays = []
#                     if add_caption and caption_text.strip():
#                         overlays.append({
#                             "text": caption_text.strip(),
#                             "start": 0.2,
#                             "end": max(0.2, seconds - 0.2),
#                             "pos": ("center", "bottom"),
#                             "fontsize": 42,
#                             "fade": 0.3,
#                         })
#                     scenes.append({
#                         "image": p,
#                         "duration": float(seconds),
#                         "motion": motion,
#                         "overlays": overlays
#                     })

#                 name = safe_name("motion", "mp4")
#                 path = os.path.join(CFG.output_dir, "video", name)
#                 with st.spinner("Rendering motion video on CPU…"):
#                     _ST["motion"].make_motion_video(
#                         scenes=scenes,
#                         out_path=path,
#                         fps=int(fps),
#                         crossfade=float(crossfade),
#                         audio_path=None if bg_audio == "(none)" else bg_audio,
#                         preset="medium",
#                         threads=1,
#                     )
#                 st.success("Done ✅")
#                 st.video(path)
#                 save_json(path + ".json", {"scenes": scenes, "fps": int(fps), "crossfade": float(crossfade), "audio": None if bg_audio == "(none)" else bg_audio})
#                 st.caption(f"Saved: {path}")
