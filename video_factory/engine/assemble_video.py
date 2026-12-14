"""Generic Stage 6: Assemble video clips, title cards, color grade, layered audio & subtitles."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from common import (
    ProjectPaths,
    ensure_ffmpeg_on_path,
    get_ffmpeg_exe,
    load_config,
    resolve_font_path,
    resolve_fonts_dir,
    setup_logging,
    validate_audio_file,
    validate_video_file,
)
from gpu_accel import get_h264_encoder_args, has_nvenc
from subtitles import compute_scene_timeline


def _load_font(paths: ProjectPaths, size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = resolve_font_path(paths, bold=bold)
    if path:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def render_overlay_png(
    paths: ProjectPaths,
    primary: str,
    secondary: str,
    is_title_card: bool,
    width: int,
    height: int,
    aspect: str,
    out_png: Path,
) -> Path:
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow_layer)
    draw = ImageDraw.Draw(canvas)

    is_year = primary.strip().isdigit() and len(primary.strip()) == 4
    scale_ref = min(width, height) / 1080.0
    primary_size = int((92 if is_year else (66 if is_title_card else 54)) * scale_ref)
    secondary_size = int((44 if is_title_card else 40) * scale_ref)

    if is_title_card:
        y_cursor = int(height * 0.40)
    else:
        y_cursor = int(height * (0.11 if aspect == "9:16" else 0.08))

    margin_x = 140 if aspect == "16:9" else 90
    max_text_w = width - 2 * margin_x

    def _fit_font(text: str, base_size: int, bold: bool) -> ImageFont.ImageFont:
        size = base_size
        while size >= 26:
            f = _load_font(paths, size, bold=bold)
            bbox = draw.textbbox((0, 0), text, font=f)
            if (bbox[2] - bbox[0]) <= max_text_w:
                return f
            size -= 4
        return _load_font(paths, 26, bold=bold)

    def _draw_centered(text: str, base_size: int, bold: bool, y: int, color: tuple[int, int, int, int]) -> int:
        font = _fit_font(text, base_size, bold)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        x = (width - tw) // 2
        y_draw = y - bbox[1]
        s_draw.text((x + 3, y_draw + 4), text, font=font, fill=(0, 0, 0, 225))
        draw.text((x, y_draw), text, font=font, fill=color)
        return y + th + 24

    if primary:
        for line in primary.split("\n"):
            y_cursor = _draw_centered(line.strip(), primary_size, True, y_cursor, (255, 255, 255, 245))
    if secondary:
        bar_w = int(140 * scale_ref)
        bar_x0 = (width - bar_w) // 2
        bar_y = y_cursor + 2
        draw.rectangle([bar_x0, bar_y, bar_x0 + bar_w, bar_y + 4], fill=(224, 182, 114, 220))
        y_cursor = bar_y + 24
        for line in secondary.split("\n"):
            y_cursor = _draw_centered(line.strip(), secondary_size, False, y_cursor, (242, 236, 224, 238))

    composed = Image.alpha_composite(shadow_layer.filter(ImageFilter.GaussianBlur(radius=6)), canvas)
    composed.save(out_png, format="PNG")
    return out_png


def build_master_audio(paths: ProjectPaths, timeline: list[dict[str, Any]], total_dur: float, out_wav: Path, logger) -> Path:
    ffmpeg = get_ffmpeg_exe()
    music_wav = paths.audio_dir / "soundtrack_orchestral.wav"
    impact_wav = paths.audio_dir / "transition_impact.wav"

    if not validate_audio_file(music_wav):
        raise FileNotFoundError(f"Missing soundtrack: {music_wav}")

    inputs: list[str] = ["-i", str(music_wav)]
    filter_parts: list[str] = []
    idx = 1

    narr_labels: list[str] = []
    for entry in timeline:
        n_path = paths.audio_dir / f"narration_{entry['id']}.wav"
        if not validate_audio_file(n_path):
            logger.warning("Missing narration for %s; skipping voice track.", entry["id"])
            continue
        delay_ms = int(round((entry["timeline_start"] + entry["narration_delay"]) * 1000))
        inputs.extend(["-i", str(n_path)])
        lbl = f"[narr{idx}]"
        filter_parts.append(f"[{idx}:a]aresample=48000,adelay={delay_ms}|{delay_ms},volume=1.40{lbl}")
        narr_labels.append(lbl)
        idx += 1

    amb_labels: list[str] = []
    for entry in timeline:
        a_path = paths.audio_dir / f"ambience_{entry['id']}.wav"
        if not validate_audio_file(a_path):
            continue
        delay_ms = int(round(entry["timeline_start"] * 1000))
        inputs.extend(["-i", str(a_path)])
        lbl = f"[amb{idx}]"
        filter_parts.append(
            f"[{idx}:a]aresample=48000,atrim=0:{entry['duration_sec']:.3f},adelay={delay_ms}|{delay_ms},volume=0.25{lbl}"
        )
        amb_labels.append(lbl)
        idx += 1

    imp_labels: list[str] = []
    if validate_audio_file(impact_wav):
        for entry in timeline[1:]:
            delay_ms = max(0, int(round((entry["timeline_start"] - 0.15) * 1000)))
            inputs.extend(["-i", str(impact_wav)])
            lbl = f"[imp{idx}]"
            filter_parts.append(f"[{idx}:a]aresample=48000,adelay={delay_ms}|{delay_ms},volume=0.20{lbl}")
            imp_labels.append(lbl)
            idx += 1

    if narr_labels:
        filter_parts.append(f"{''.join(narr_labels)}amix=inputs={len(narr_labels)}:normalize=0:dropout_transition=0,asplit=2[narr_mix][narr_sc]")
        filter_parts.append(f"[0:a]aresample=48000,atrim=0:{total_dur:.3f},volume=0.36[music_trim]")
        filter_parts.append("[music_trim][narr_sc]sidechaincompress=threshold=0.016:ratio=6.0:attack=35:release=360[music_ducked]")
    else:
        filter_parts.append(f"[0:a]aresample=48000,atrim=0:{total_dur:.3f},volume=0.36[music_ducked]")

    mix_inputs = ["[music_ducked]"]
    if narr_labels:
        mix_inputs.append("[narr_mix]")
    mix_inputs.extend(amb_labels)
    mix_inputs.extend(imp_labels)

    filter_parts.append(
        f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:normalize=0:dropout_transition=0,"
        f"atrim=0:{total_dur:.3f},afade=t=out:st={max(0.0, total_dur - 2.2):.3f}:d=2.2,"
        f"loudnorm=I=-14:TP=-1.0:LRA=9[aout]"
    )

    proc = subprocess.run(
        [ffmpeg, "-y", *inputs, "-filter_complex", ";".join(filter_parts), "-map", "[aout]", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(out_wav)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio mix failed: {proc.stderr[-800:]}")
    return out_wav


def run(paths: ProjectPaths, *, burn_subtitles: bool = True) -> Path:
    logger = setup_logging("assemble_video", paths)
    paths.ensure_dirs()
    ensure_ffmpeg_on_path(paths)
    config = load_config(paths)
    proj = config["project"]
    width, height, fps = int(proj["width"]), int(proj["height"]), int(proj["fps"])
    aspect = proj.get("aspect_ratio", "9:16")
    trans_dur = float(proj.get("transition_duration", 0.6))
    archival_end = bool(proj.get("ending_archival_grade", True))
    scenes = config["scenes"]
    timeline = compute_scene_timeline(config)

    overlay_dir = paths.output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    scene_inputs: list[tuple[Path, float, float]] = []  # (path, target_dur, slow_factor)
    overlays: list[tuple[Path, float, float]] = []

    for scene, tl in zip(scenes, timeline):
        scene_id = scene["id"]
        src_clip = paths.video_dir / f"{scene_id}.mp4"
        meta = validate_video_file(src_clip)
        if not meta:
            raise FileNotFoundError(f"Missing or corrupt video for {scene_id}: {src_clip}")
        target_dur = float(scene["duration_sec"])
        slow_factor = float(scene.get("slow_motion_factor", 1.0))
        scene_inputs.append((src_clip, target_dur, slow_factor))

        ost = scene.get("on_screen_text", {})
        primary = (ost.get("primary") or "").strip()
        secondary = (ost.get("secondary") or "").strip()
        if primary or secondary:
            png_path = overlay_dir / f"title_{scene_id}.png"
            render_overlay_png(paths, primary, secondary, bool(ost.get("is_title_card", False)), width, height, aspect, png_path)
            s_off = float(ost.get("start_offset", 0.5))
            e_off = float(ost.get("end_offset", target_dur - 0.5))
            overlays.append((png_path, tl["timeline_start"] + s_off, max(1.0, e_off - s_off)))

    total_dur = timeline[-1]["timeline_end"]
    master_audio = paths.output_dir / f"{paths.slug}_master_audio.wav"
    logger.info("Mixing audio tracks...")
    build_master_audio(paths, timeline, total_dur, master_audio, logger)

    ffmpeg = get_ffmpeg_exe()
    inputs: list[str] = []
    for p, _, _ in scene_inputs:
        inputs.extend(["-i", str(p)])
    for png_path, _, dur_t in overlays:
        inputs.extend(["-loop", "1", "-t", f"{dur_t:.3f}", "-i", str(png_path)])
    audio_idx = len(scene_inputs) + len(overlays)
    inputs.extend(["-i", str(master_audio)])

    filters: list[str] = []
    n_scenes = len(scene_inputs)
    for i, (src_p, target_dur, slow_factor) in enumerate(scene_inputs):
        clip_meta = validate_video_file(src_p)
        src_dur = float(clip_meta["duration_sec"]) if clip_meta else target_dur
        # Apply slow-motion / exact duration fit directly in FFmpeg (zero redundant intermediate re-encode)
        pts_factor = (1.0 / slow_factor) if abs(slow_factor - 1.0) > 0.01 else (target_dur / src_dur if src_dur < target_dur - 0.05 else 1.0)
        prep_chain = (
            f"[{i}:v]setpts={pts_factor:.4f}*PTS,scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},fps={fps},trim=duration={target_dur:.3f},setpts=PTS-STARTPTS,fps={fps},settb=1/30000"
        )
        if i == 0:
            filters.append(f"{prep_chain},fade=t=in:st=0:d=0.80[v{i}]")
        elif i == n_scenes - 1 and archival_end:
            fade_st = max(1.0, target_dur * 0.40)
            filters.append(
                f"{prep_chain},split=2[sf_raw][sf_sep];"
                "[sf_sep]colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131,"
                "eq=saturation=0.55:contrast=1.08,format=yuva420p,"
                f"colorchannelmixer=aa=0.72,fade=t=in:st={fade_st:.2f}:d=3.0:alpha=1[sf_ov];"
                f"[sf_raw][sf_ov]overlay=0:0:shortest=1,fps={fps},settb=1/30000,format=yuv420p[v{i}]"
            )
        else:
            filters.append(f"{prep_chain}[v{i}]")

    cur_label = "[v0]"
    for i in range(1, n_scenes):
        offset = timeline[i]["timeline_start"]
        next_label = f"[xf{i}]"
        filters.append(f"{cur_label}[v{i}]xfade=transition=fade:duration={trans_dur:.3f}:offset={offset:.3f}{next_label}")
        cur_label = next_label

    fade_out_st = max(0.0, total_dur - 1.8)
    filters.append(
        f"{cur_label}eq=contrast=1.05:saturation=0.92:brightness=-0.01,"
        f"curves=m='0/0 0.25/0.22 0.78/0.80 1/1',vignette=PI/7,"
        f"fade=t=out:st={fade_out_st:.3f}:d=1.8[graded]"
    )
    cur_label = "[graded]"

    for k, (_, start_t, dur_t) in enumerate(overlays):
        inp_idx = n_scenes + k
        ov_lbl, out_lbl = f"[ov{k}]", f"[with_ov{k}]"
        fo_st = max(0.0, dur_t - 0.45)
        filters.append(
            f"[{inp_idx}:v]format=rgba,fade=t=in:st=0:d=0.45:alpha=1,fade=t=out:st={fo_st:.3f}:d=0.45:alpha=1,"
            f"setpts=PTS-STARTPTS+{start_t:.3f}/TB{ov_lbl}"
        )
        filters.append(f"{cur_label}{ov_lbl}overlay=0:0:enable='between(t,{start_t:.3f},{start_t + dur_t:.3f})':eof_action=pass{out_lbl}")
        cur_label = out_lbl

    ass_path = paths.output_dir / f"{paths.slug}_subtitles.ass"
    if burn_subtitles and ass_path.exists():
        ass_esc = ass_path.resolve().as_posix().replace(":", r"\:")
        fonts_esc = resolve_fonts_dir(paths).resolve().as_posix().replace(":", r"\:")
        filters.append(f"{cur_label}ass='{ass_esc}':fontsdir='{fonts_esc}',format=yuv420p[vout]")
    else:
        filters.append(f"{cur_label}format=yuv420p[vout]")

    final_mp4 = paths.output_dir / f"{paths.slug}_final.mp4"
    enc_args = get_h264_encoder_args(cq=18, cpu_preset="medium", cpu_crf=18)
    logger.info(
        "Final render via FFmpeg (%s) -> %s",
        "h264_nvenc GPU" if has_nvenc() else "libx264 CPU",
        final_mp4.name,
    )
    proc = subprocess.run(
        [
            ffmpeg, "-y", *inputs, "-filter_complex", ";".join(filters),
            "-map", "[vout]", "-map", f"{audio_idx}:a:0",
            *enc_args, "-pix_fmt", "yuv420p", "-r", str(fps),
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart",
            str(final_mp4),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg final render failed: {proc.stderr[-1200:]}")

    meta = validate_video_file(final_mp4, min_duration_sec=10.0)
    if not meta:
        raise RuntimeError(f"Final MP4 failed validation: {final_mp4}")

    logger.info("FINAL RENDER COMPLETE: %s (%dx%d @ %.1ffps, %.2fs)", final_mp4.name, meta["width"], meta["height"], meta["fps"], meta["duration_sec"])
    return final_mp4
