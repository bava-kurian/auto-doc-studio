"""Generic Stage 2: Animate reference scene images into 5-10s video segments."""

from __future__ import annotations

import base64
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import requests

from common import (
    ProjectPaths,
    check_credentials,
    filter_scenes,
    get_ffmpeg_exe,
    has_credential,
    load_cache_manifest,
    load_config,
    prompt_hash,
    retry_call,
    save_cache_manifest,
    setup_logging,
    validate_image_file,
    validate_video_file,
)
from gpu_accel import get_h264_encoder_args, has_moderngl_gpu, has_nvenc, render_parallax_gpu


def _image_to_data_uri(image_path: Path) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _download_file(url: str, out_path: Path) -> None:
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with out_path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)


def _normalize_video_to_spec(
    src_path: Path, dst_path: Path, width: int, height: int, fps: int, target_duration: float
) -> None:
    ffmpeg = get_ffmpeg_exe()
    tmp_path = dst_path.with_suffix(".tmp.mp4")
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},fps={fps},format=yuv420p"
    )
    enc_args = get_h264_encoder_args(cq=19, cpu_preset="medium", cpu_crf=18)
    proc = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(src_path), "-t", f"{target_duration:.3f}",
            "-vf", vf, "-an", *enc_args, "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg video normalization failed: {proc.stderr[-600:]}")
    tmp_path.replace(dst_path)


def generate_via_fal(image_path: Path, prompt: str, duration_sec: float, aspect: str, out_path: Path) -> None:
    import fal_client

    model = os.getenv("FAL_VIDEO_MODEL", "fal-ai/kling-video/v1.6/pro/image-to-video")
    image_url = fal_client.upload_file(str(image_path))
    result = fal_client.subscribe(
        model,
        arguments={
            "prompt": prompt,
            "image_url": image_url,
            "duration": "10" if duration_sec > 6.5 else "5",
            "aspect_ratio": aspect,
        },
    )
    _download_file(result["video"]["url"], out_path)


def generate_via_runway(image_path: Path, prompt: str, duration_sec: float, aspect: str, out_path: Path) -> None:
    api_key = os.environ["RUNWAY_API_KEY"]
    ratio = {"16:9": "1280:720", "1:1": "960:960"}.get(aspect, "720:1280")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "X-Runway-Version": "2024-11-06",
        "Content-Type": "application/json",
    }
    resp = requests.post(
        "https://api.dev.runwayml.com/v1/image_to_video",
        json={
            "model": os.getenv("RUNWAY_VIDEO_MODEL", "gen4_turbo"),
            "promptImage": _image_to_data_uri(image_path),
            "promptText": prompt[:1000],
            "ratio": ratio,
            "duration": 10 if duration_sec > 6.5 else 5,
        },
        headers=headers,
        timeout=60,
    )
    resp.raise_for_status()
    task_id = resp.json()["id"]
    for _ in range(120):
        time.sleep(5)
        poll = requests.get(f"https://api.dev.runwayml.com/v1/tasks/{task_id}", headers=headers, timeout=30)
        poll.raise_for_status()
        data = poll.json()
        if data.get("status") == "SUCCEEDED":
            _download_file(data["output"][0], out_path)
            return
        if data.get("status") in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"Runway task failed: {data}")
    raise TimeoutError(f"Runway task {task_id} timed out.")


def generate_via_luma(image_path: Path, prompt: str, duration_sec: float, aspect: str, out_path: Path) -> None:
    api_key = os.environ["LUMA_API_KEY"]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    resp = requests.post(
        "https://api.lumalabs.ai/dream-machine/v1/generations",
        json={
            "prompt": prompt,
            "aspect_ratio": aspect,
            "loop": False,
            "duration": "9s" if duration_sec > 6.5 else "5s",
            "keyframes": {"frame0": {"type": "image", "url": _image_to_data_uri(image_path)}},
        },
        headers=headers,
        timeout=60,
    )
    resp.raise_for_status()
    gen_id = resp.json()["id"]
    for _ in range(120):
        time.sleep(5)
        poll = requests.get(f"https://api.lumalabs.ai/dream-machine/v1/generations/{gen_id}", headers=headers, timeout=30)
        poll.raise_for_status()
        data = poll.json()
        if data.get("state") == "completed":
            _download_file(data["assets"]["video"], out_path)
            return
        if data.get("state") == "failed":
            raise RuntimeError(f"Luma failed: {data}")
    raise TimeoutError(f"Luma generation {gen_id} timed out.")


def generate_via_replicate(image_path: Path, prompt: str, duration_sec: float, aspect: str, out_path: Path) -> None:
    import replicate

    model = os.getenv("REPLICATE_VIDEO_MODEL", "kwaivgi/kling-v1.6-pro")
    with image_path.open("rb") as img_f:
        output = replicate.run(
            model,
            input={
                "prompt": prompt,
                "start_image": img_f,
                "duration": 10 if duration_sec > 6.5 else 5,
                "aspect_ratio": aspect,
            },
        )
    url = output[0] if isinstance(output, (list, tuple)) else str(output)
    _download_file(url, out_path)


def generate_via_diffusers(image_path: Path, duration_sec: float, fps: int, aspect: str, out_path: Path) -> None:
    import torch
    from diffusers import StableVideoDiffusionPipeline
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("Local SVD requires a CUDA GPU.")
    svd_w, svd_h = {"16:9": (1024, 576), "1:1": (768, 768)}.get(aspect, (576, 1024))
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        os.getenv("LOCAL_VIDEO_MODEL", "stabilityai/stable-video-diffusion-img2vid-xt"),
        torch_dtype=torch.float16,
        variant="fp16",
    )
    pipe.enable_model_cpu_offload()
    img = Image.open(image_path).convert("RGB").resize((svd_w, svd_h))
    frames = pipe(img, decode_chunk_size=4, num_frames=25, motion_bucket_id=110).frames[0]

    tmp_raw = out_path.with_suffix(".svd_raw.mp4")
    writer = cv2.VideoWriter(str(tmp_raw), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (svd_w, svd_h))
    for pil_f in frames:
        writer.write(cv2.cvtColor(np.array(pil_f), cv2.COLOR_RGB2BGR))
    writer.release()

    ffmpeg = get_ffmpeg_exe()
    speed_factor = max(0.25, duration_sec / (len(frames) / 8.0))
    subprocess.run(
        [
            ffmpeg, "-y", "-i", str(tmp_raw),
            "-vf", f"setpts={speed_factor:.4f}*PTS,minterpolate=fps={fps}:mi_mode=mci",
            "-t", f"{duration_sec:.3f}", str(out_path),
        ],
        check=True,
        capture_output=True,
    )
    tmp_raw.unlink(missing_ok=True)


def _compute_depth_layers(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_smooth = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), sigmaX=max(4.0, w * 0.04))
    edge_norm = edge_smooth / (edge_smooth.max() + 1e-6)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    y_norm = yy / max(1, h - 1)
    x_norm = (xx - w * 0.5) / max(1.0, w * 0.5)
    center_prior = np.exp(-(x_norm**2) * 1.4) * np.clip((y_norm - 0.15) / 0.75, 0.0, 1.0)
    fg_mask = np.clip(0.58 * center_prior + 0.42 * edge_norm, 0.0, 1.0)
    fg_mask = cv2.GaussianBlur(fg_mask, (0, 0), sigmaX=max(3.0, w * 0.03))
    fg_mask = np.clip((fg_mask - 0.22) / 0.55, 0.0, 1.0)
    return fg_mask[..., None], y_norm


def _apply_camera_transform(
    img: np.ndarray, t_norm: float, motion_kind: str, seed_offset: float, layer_scale: float = 1.0
) -> np.ndarray:
    h, w = img.shape[:2]
    ease = 0.5 - 0.5 * math.cos(math.pi * t_norm)
    zoom, tx, ty, rot_deg = 1.04, 0.0, 0.0, 0.0

    if motion_kind in ("dolly_in", "dolly_in_closeup", "slow_push_detail"):
        zoom = 1.02 + 0.12 * ease * layer_scale
        ty = -0.015 * h * ease * layer_scale
    elif motion_kind in ("gradual_pullback", "slow_pullback_sunset"):
        zoom = 1.15 - 0.11 * ease * layer_scale
        ty = 0.01 * h * (1.0 - ease) * layer_scale
    elif motion_kind in ("pan_right_push", "slow_pan_left_to_right"):
        zoom = 1.09 + 0.03 * ease * layer_scale
        tx = (-0.045 + 0.09 * ease) * w * layer_scale
    elif motion_kind == "settle_on_subject":
        zoom = 1.07 + 0.07 * ease * layer_scale
        tx = (0.03 * (1.0 - ease)) * w * layer_scale
    elif motion_kind in ("handheld_track", "handheld_closeup", "low_angle_track"):
        zoom = 1.08 + 0.06 * ease * layer_scale
        tx = (-0.025 + 0.05 * ease) * w * layer_scale + math.sin(t_norm * 11.0 + seed_offset) * 0.004 * w
        ty = math.cos(t_norm * 8.5 + seed_offset) * 0.004 * h
        rot_deg = math.sin(t_norm * 6.0 + seed_offset) * 0.35
    elif motion_kind == "slow_motion_orbit":
        zoom = 1.08 + 0.05 * math.sin(math.pi * t_norm) * layer_scale
        tx = math.sin(math.pi * t_norm) * 0.025 * w * layer_scale
        rot_deg = (ease - 0.5) * 0.6
    else:
        zoom = 1.03 + 0.04 * ease * layer_scale
        ty = -0.008 * h * ease * layer_scale

    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), rot_deg, zoom)
    mat[0, 2] += tx
    mat[1, 2] += ty
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def generate_via_local_parallax(
    image_path: Path,
    scene_num: int,
    motion_kind: str,
    particle_kind: str,
    duration_sec: float,
    width: int,
    height: int,
    fps: int,
    out_path: Path,
) -> None:
    """Synthesize dynamic 2.5D parallax, particle atmosphere, and camera motion locally."""
    src = cv2.imread(str(image_path))
    if src is None:
        raise RuntimeError(f"Failed to read reference image: {image_path}")
    src = cv2.resize(src, (width, height), interpolation=cv2.INTER_LANCZOS4)

    fg_mask, y_norm = _compute_depth_layers(src)
    bg_soft = cv2.GaussianBlur(src, (0, 0), sigmaX=1.8)
    total_frames = max(1, int(round(duration_sec * fps)))
    rng = np.random.default_rng(seed=2025 + scene_num * 37)

    num_particles = 0 if particle_kind in ("none", "radar") else (55 if particle_kind in ("smoke", "embers", "snow", "underwater") else 34)
    px = rng.uniform(0, width, size=num_particles)
    py = rng.uniform(0, height, size=num_particles)
    pvx = rng.uniform(0.5, 2.0, size=num_particles) * (1.3 if particle_kind == "smoke" else 0.7)
    pvy = (
        rng.uniform(0.6, 1.8, size=num_particles)
        if particle_kind == "snow"
        else (rng.uniform(-0.4, 0.3, size=num_particles) if particle_kind == "underwater" else rng.uniform(-0.9, 0.25, size=num_particles))
    )
    psize = rng.uniform(1.5, 4.0, size=num_particles)

    ffmpeg = get_ffmpeg_exe()
    tmp_path = out_path.with_suffix(".tmp.mp4")
    proc = subprocess.Popen(
        [
            ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    vignette = np.clip(
        1.0 - 0.26 * (((xx - width * 0.5) / (width * 0.55)) ** 2 + ((yy - height * 0.5) / (height * 0.55)) ** 2),
        0.65,
        1.0,
    )[..., None]

    smoke_base = rng.normal(0.5, 0.25, size=(max(8, height // 16), max(8, width // 16))).astype(np.float32)
    smoke_base = cv2.GaussianBlur(cv2.resize(smoke_base, (width, height), interpolation=cv2.INTER_CUBIC), (0, 0), sigmaX=45)
    smoke_base = np.clip(smoke_base, 0.0, 1.0)

    use_gpu = os.getenv("USE_GPU", "1") != "0" and has_moderngl_gpu()
    if use_gpu:
        render_parallax_gpu(
            src,
            bg_soft,
            fg_mask,
            smoke_base,
            scene_num=scene_num,
            motion_kind=motion_kind,
            particle_kind=particle_kind,
            duration_sec=duration_sec,
            width=width,
            height=height,
            fps=fps,
            out_path=out_path,
        )
        return

    try:
        for idx in range(total_frames):
            t_norm = idx / max(1, total_frames - 1)
            bg_layer = _apply_camera_transform(bg_soft, t_norm, motion_kind, scene_num * 1.7, 0.65)
            fg_layer = _apply_camera_transform(src, t_norm, motion_kind, scene_num * 1.7, 1.22)
            mask_moved = _apply_camera_transform(fg_mask, t_norm, motion_kind, scene_num * 1.7, 1.22)
            if mask_moved.ndim == 2:
                mask_moved = mask_moved[..., None]

            frame = fg_layer.astype(np.float32) * mask_moved + bg_layer.astype(np.float32) * (1.0 - mask_moved)

            if particle_kind in ("smoke", "dust", "embers", "underwater"):
                shift_x = int(idx * (1.6 if particle_kind == "smoke" else 0.9)) % width
                smoke_shifted = np.roll(smoke_base, shift_x, axis=1)
                upper_weight = np.clip(1.0 - y_norm * 1.35, 0.0, 1.0)
                haze_strength = 0.14 if particle_kind == "smoke" else (0.10 if particle_kind == "underwater" else 0.07)
                haze = (smoke_shifted * upper_weight * haze_strength)[..., None]
                if particle_kind == "smoke":
                    tint = np.array([175.0, 182.0, 190.0], dtype=np.float32)
                elif particle_kind == "underwater":
                    tint = np.array([145.0, 125.0, 65.0], dtype=np.float32)
                else:
                    tint = np.array([165.0, 190.0, 215.0], dtype=np.float32)
                frame = frame * (1.0 - haze) + tint * haze

            frame = frame * vignette
            grain = rng.normal(0.0, 2.0, size=(height // 2, width // 2, 1)).astype(np.float32)
            grain = cv2.resize(grain, (width, height), interpolation=cv2.INTER_NEAREST)[..., None]
            frame = np.clip(frame + grain, 0, 255).astype(np.uint8)

            if particle_kind == "radar":
                overlay = frame.copy()
                cx, cy = width // 2, int(height * 0.52)
                ang = (idx * 2.4) % 360.0
                rad_len = int(min(width, height) * 0.42)
                ex = int(cx + rad_len * math.cos(math.radians(ang)))
                ey = int(cy + rad_len * math.sin(math.radians(ang)))
                cv2.line(overlay, (cx, cy), (ex, ey), (110, 235, 160), 3, lineType=cv2.LINE_AA)
                pulse_r = int(((idx * 5) % rad_len) + 20)
                cv2.circle(overlay, (cx, cy), pulse_r, (110, 235, 160), 2, lineType=cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.20, frame, 0.80, 0, dst=frame)
            elif num_particles > 0:
                overlay = frame.copy()
                px_cur = (px + idx * pvx) % width
                py_cur = (py + idx * pvy + np.sin(idx * 0.06 + px) * 4.0) % height
                if particle_kind == "embers":
                    p_color = (90, 165, 255)
                elif particle_kind == "snow":
                    p_color = (235, 240, 245)
                elif particle_kind == "underwater":
                    p_color = (210, 195, 145)
                else:
                    p_color = (180, 205, 225)
                for p_i in range(num_particles):
                    cv2.circle(overlay, (int(px_cur[p_i]), int(py_cur[p_i])), max(1, int(round(psize[p_i]))), p_color, -1, lineType=cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, dst=frame)

            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore")
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg pipe failed ({ret}): {stderr[-600:]}")
    tmp_path.replace(out_path)


def _concat_segments(segments: list[Path], out_path: Path) -> None:
    if len(segments) == 1:
        if segments[0] != out_path:
            shutil.copy2(segments[0], out_path)
        return
    ffmpeg = get_ffmpeg_exe()
    list_file = out_path.with_suffix(".concat.txt")
    list_file.write_text("\n".join(f"file '{s.resolve().as_posix()}'" for s in segments), encoding="utf-8")
    tmp_path = out_path.with_suffix(".tmp.mp4")
    proc = subprocess.run(
        [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    list_file.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Segment concat failed: {proc.stderr[-500:]}")
    tmp_path.replace(out_path)


def select_backend(requested: str, logger) -> str:
    if requested != "auto":
        return requested
    for env_var, name in (
        ("FAL_KEY", "fal"),
        ("RUNWAY_API_KEY", "runway"),
        ("LUMA_API_KEY", "luma"),
        ("REPLICATE_API_TOKEN", "replicate"),
    ):
        if has_credential(env_var):
            return name
    try:
        import torch

        if torch.cuda.is_available():
            return "diffusers"
    except Exception:
        pass
    logger.warning("No I2V API key or CUDA GPU detected; using 'local_parallax' motion synthesizer.")
    return "local_parallax"


def run(
    paths: ProjectPaths,
    *,
    scene_filter: str | None = None,
    backend: str | None = None,
    force: bool = False,
) -> list[Path]:
    logger = setup_logging("generate_videos", paths)
    paths.ensure_dirs()
    config = load_config(paths)
    proj = config["project"]
    width, height, fps = int(proj["width"]), int(proj["height"]), int(proj["fps"])
    aspect = proj.get("aspect_ratio", "9:16")
    scenes = filter_scenes(config, scene_filter)

    check_credentials(["FAL_KEY", "RUNWAY_API_KEY", "LUMA_API_KEY", "REPLICATE_API_TOKEN"], logger)
    chosen = select_backend(backend or os.getenv("VIDEO_BACKEND", "auto"), logger)
    gpu_tag = ""
    if chosen == "local_parallax":
        gpu_tag = f" [GPU: ModernGL={'ON' if has_moderngl_gpu() else 'OFF'}, NVENC={'ON' if has_nvenc() else 'OFF'}]"
    logger.info("Video backend: %s%s (%dx%d @ %dfps)", chosen, gpu_tag, width, height, fps)

    manifest = load_cache_manifest(paths)
    vid_cache = manifest.setdefault("videos", {})
    scene_outputs: list[Path] = []

    for scene in scenes:
        scene_id = scene["id"]
        scene_num = int(scene["scene_number"])
        ref_image = paths.images_dir / f"{scene_id}.png"
        if not validate_image_file(ref_image):
            raise FileNotFoundError(f"Reference image missing for {scene_id}: {ref_image}")

        segments = scene.get("video_segments") or [
            {
                "segment_id": f"{scene_id}_seg_01",
                "duration_sec": scene["duration_sec"],
                "camera_motion": scene.get("camera_motion", "dolly_in"),
                "motion_prompt": scene.get("video_prompt", scene["image_prompt"]),
            }
        ]
        particle_kind = scene.get("particles", "dust")
        segment_paths: list[Path] = []

        for seg in segments:
            seg_id = seg["segment_id"]
            seg_dur = float(seg["duration_sec"])
            seg_motion = seg.get("camera_motion", scene.get("camera_motion", "dolly_in"))
            seg_prompt = seg.get("motion_prompt", scene.get("video_prompt", ""))
            seg_out = paths.video_dir / f"{seg_id}.mp4"
            p_hash = prompt_hash(f"{seg_prompt}|{seg_motion}|{particle_kind}|{seg_dur}|{width}x{height}|{chosen}")

            cached = vid_cache.get(seg_id, {})
            meta = validate_video_file(seg_out, min_duration_sec=max(1.0, seg_dur - 1.5))
            if not force and meta and cached.get("prompt_hash") == p_hash:
                logger.info("[CACHE HIT] %s (%.2fs)", seg_id, meta["duration_sec"])
                segment_paths.append(seg_out)
                continue

            logger.info("Generating %s (%.1fs, motion=%s) via %s...", seg_id, seg_dur, seg_motion, chosen)
            raw_dl = seg_out.with_suffix(".raw.mp4")

            def _invoke() -> None:
                if chosen == "fal":
                    generate_via_fal(ref_image, seg_prompt, seg_dur, aspect, raw_dl)
                    _normalize_video_to_spec(raw_dl, seg_out, width, height, fps, seg_dur)
                elif chosen == "runway":
                    generate_via_runway(ref_image, seg_prompt, seg_dur, aspect, raw_dl)
                    _normalize_video_to_spec(raw_dl, seg_out, width, height, fps, seg_dur)
                elif chosen == "luma":
                    generate_via_luma(ref_image, seg_prompt, seg_dur, aspect, raw_dl)
                    _normalize_video_to_spec(raw_dl, seg_out, width, height, fps, seg_dur)
                elif chosen == "replicate":
                    generate_via_replicate(ref_image, seg_prompt, seg_dur, aspect, raw_dl)
                    _normalize_video_to_spec(raw_dl, seg_out, width, height, fps, seg_dur)
                elif chosen == "diffusers":
                    generate_via_diffusers(ref_image, seg_dur, fps, aspect, raw_dl)
                    _normalize_video_to_spec(raw_dl, seg_out, width, height, fps, seg_dur)
                elif chosen == "local_parallax":
                    generate_via_local_parallax(
                        ref_image, scene_num, seg_motion, particle_kind, seg_dur, width, height, fps, seg_out
                    )
                else:
                    raise ValueError(f"Unsupported video backend: {chosen}")

            retry_call(_invoke, logger=logger, operation_name=f"Video[{seg_id}]")
            raw_dl.unlink(missing_ok=True)

            meta = validate_video_file(seg_out, min_duration_sec=max(1.0, seg_dur - 1.5))
            if not meta:
                raise RuntimeError(f"Generated video failed validation: {seg_out}")

            vid_cache[seg_id] = {"prompt_hash": p_hash, "backend": chosen, "meta": meta}
            save_cache_manifest(paths, manifest)
            segment_paths.append(seg_out)

        scene_video = paths.video_dir / f"{scene_id}.mp4"
        _concat_segments(segment_paths, scene_video)
        if not validate_video_file(scene_video):
            raise RuntimeError(f"Assembled scene video failed validation: {scene_video}")
        scene_outputs.append(scene_video)

    return scene_outputs
