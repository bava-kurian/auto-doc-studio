"""GPU acceleration helpers: NVENC hardware encoding & ModernGL shader video renderer."""

from __future__ import annotations

import math
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from common import get_ffmpeg_exe

PARALLAX_VERT_SHADER = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = in_pos * 0.5 + 0.5;
}
"""

PARALLAX_FRAG_SHADER = """
#version 330
uniform sampler2D u_fg;
uniform sampler2D u_bg;
uniform sampler2D u_mask;
uniform sampler2D u_smoke;

uniform vec2 u_res;
uniform vec4 u_cam_bg;    // zoom, tx_uv, ty_uv, rot_rad
uniform vec4 u_cam_fg;    // zoom, tx_uv, ty_uv, rot_rad
uniform int u_particle_mode; // 0=none, 1=dust, 2=smoke, 3=embers, 4=snow, 5=underwater, 6=radar
uniform float u_time;
uniform float u_frame_idx;
uniform float u_seed;

in vec2 v_uv;
out vec4 fragColor;

vec2 apply_cam(vec2 uv, vec4 cam, vec2 res) {
    // Both uploaded texture row-0 and FBO readback row-0 correspond to image top (uv.y = 0)
    vec2 p = uv - vec2(0.5);
    // Aspect-correct rotation
    float aspect = res.x / res.y;
    vec2 pa = vec2(p.x * aspect, p.y);
    float c = cos(cam.w);
    float s = sin(cam.w);
    vec2 pr = vec2(pa.x * c - pa.y * s, pa.x * s + pa.y * c);
    pr.x /= aspect;
    // Apply inverse zoom & translation
    vec2 out_uv = pr / max(0.001, cam.x) - vec2(cam.y, cam.z) + vec2(0.5);
    // Mirror-reflect border matching cv2.BORDER_REFLECT_101
    out_uv = abs(mod(out_uv + 1.0, 2.0) - 1.0);
    return out_uv;
}

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

void main() {
    vec2 uv_bg = apply_cam(v_uv, u_cam_bg, u_res);
    vec2 uv_fg = apply_cam(v_uv, u_cam_fg, u_res);

    vec3 bg_col = texture(u_bg, uv_bg).rgb;
    vec3 fg_col = texture(u_fg, uv_fg).rgb;
    float m = texture(u_mask, uv_fg).r;
    vec3 col = mix(bg_col, fg_col, m);

    float y_top_down = v_uv.y;

    // Atmospheric smoke/haze drift
    if (u_particle_mode == 1 || u_particle_mode == 2 || u_particle_mode == 3 || u_particle_mode == 5) {
        float spd = (u_particle_mode == 2) ? 0.0014 : 0.0008;
        vec2 suv = vec2(fract(v_uv.x - u_frame_idx * spd), y_top_down);
        float smoke_val = texture(u_smoke, suv).r;
        float upper_w = clamp(1.0 - y_top_down * 1.35, 0.0, 1.0);
        float h_str = (u_particle_mode == 2) ? 0.14 : ((u_particle_mode == 5) ? 0.10 : 0.07);
        float haze = smoke_val * upper_w * h_str;
        vec3 tint = (u_particle_mode == 2)
            ? vec3(190.0, 182.0, 175.0) / 255.0
            : ((u_particle_mode == 5) ? vec3(65.0, 125.0, 145.0) / 255.0 : vec3(215.0, 190.0, 165.0) / 255.0);
        col = mix(col, tint, haze);
    }

    // Smooth radial vignette
    vec2 vr = (v_uv - vec2(0.5)) / vec2(0.55);
    float vig = clamp(1.0 - 0.26 * dot(vr, vr), 0.65, 1.0);
    col *= vig;

    // Subtle 35mm film grain
    float g = (hash21(floor(v_uv * u_res * 0.5) + vec2(u_frame_idx * 0.37, u_seed)) - 0.5) * 0.028;
    col = clamp(col + vec3(g), 0.0, 1.0);

    // Radar sweep + sonar pulse ring or procedural drifting particles
    if (u_particle_mode == 6) {
        vec2 center = vec2(0.5, 0.52); // 52% down in top-left coords
        vec2 d = (v_uv - center) * vec2(u_res.x / u_res.y, 1.0);
        float dist = length(d);
        float max_r = 0.42 * min(u_res.x, u_res.y) / u_res.y;
        float ang = mod(atan(d.y, d.x) + 6.2831853, 6.2831853);
        float beam_ang = mod(radians(u_frame_idx * 2.4), 6.2831853);
        float diff = mod(beam_ang - ang + 6.2831853, 6.2831853);
        if (dist < max_r && diff < 0.32) {
            float trail = (1.0 - diff / 0.32) * 0.24;
            col = mix(col, vec3(0.62, 0.94, 0.43), trail);
        }
        float pulse_r = mod(u_frame_idx * 5.0 / u_res.y, max_r) + 0.02;
        if (abs(dist - pulse_r) < 0.0028) {
            col = mix(col, vec3(0.62, 0.94, 0.43), 0.28);
        }
    } else if (u_particle_mode != 0) {
        // Multi-layer GPU particle grid (fast procedural bokeh motes)
        vec3 p_col = vec3(225.0, 205.0, 180.0) / 255.0;
        if (u_particle_mode == 3) p_col = vec3(255.0, 165.0, 90.0) / 255.0;
        else if (u_particle_mode == 4) p_col = vec3(245.0, 240.0, 235.0) / 255.0;
        else if (u_particle_mode == 5) p_col = vec3(145.0, 195.0, 210.0) / 255.0;

        float p_acc = 0.0;
        for (int layer = 0; layer < 2; layer++) {
            float scale = (layer == 0) ? 7.0 : 11.0;
            vec2 drift = (u_particle_mode == 4)
                ? vec2(u_time * 0.06, -u_time * 0.14)
                : vec2(u_time * (0.07 + 0.03 * float(layer)), u_time * 0.03);
            vec2 gv = fract((v_uv + drift) * scale + vec2(u_seed * 0.13 * float(layer + 1)));
            vec2 gid = floor((v_uv + drift) * scale + vec2(u_seed * 0.13 * float(layer + 1)));
            float rnd = hash21(gid);
            if (rnd > 0.62) {
                vec2 center = vec2(0.25 + 0.5 * hash21(gid + 1.7), 0.25 + 0.5 * hash21(gid + 9.3));
                center.y += 0.06 * sin(u_time * 1.5 + rnd * 12.0);
                float d = length(gv - center);
                float rad = 0.03 + 0.03 * fract(rnd * 17.0);
                p_acc += smoothstep(rad, rad * 0.2, d) * 0.20;
            }
        }
        col = mix(col, p_col, clamp(p_acc, 0.0, 0.28));
    }

    fragColor = vec4(col, 1.0);
}
"""


@lru_cache(maxsize=1)
def has_nvenc() -> bool:
    """Probe whether FFmpeg can encode using NVIDIA h264_nvenc on this host."""
    try:
        ff = get_ffmpeg_exe()
        enc = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10)
        if "h264_nvenc" not in enc.stdout:
            return False
        probe = subprocess.run(
            [ff, "-y", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return probe.returncode == 0
    except Exception:
        return False


def get_h264_encoder_args(*, cq: int = 19, cpu_preset: str = "medium", cpu_crf: int = 18) -> list[str]:
    """Return FFmpeg video codec flags preferring h264_nvenc with libx264 fallback."""
    if has_nvenc():
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", str(cq), "-b:v", "0"]
    return ["-c:v", "libx264", "-preset", cpu_preset, "-crf", str(cpu_crf)]


@lru_cache(maxsize=1)
def has_moderngl_gpu() -> bool:
    """Return True if a standalone ModernGL GPU context can be created."""
    try:
        import moderngl

        ctx = moderngl.create_standalone_context()
        ctx.release()
        return True
    except Exception:
        return False


def _camera_params(t_norm: float, motion_kind: str, seed_offset: float, layer_scale: float) -> tuple[float, float, float, float]:
    """Compute (zoom, tx_uv, ty_uv, rot_rad) matching the CPU camera choreography."""
    ease = 0.5 - 0.5 * math.cos(math.pi * t_norm)
    zoom, tx, ty, rot_deg = 1.04, 0.0, 0.0, 0.0

    if motion_kind in ("dolly_in", "dolly_in_closeup", "slow_push_detail"):
        zoom = 1.02 + 0.12 * ease * layer_scale
        ty = -0.015 * ease * layer_scale
    elif motion_kind in ("gradual_pullback", "slow_pullback_sunset"):
        zoom = 1.15 - 0.11 * ease * layer_scale
        ty = 0.01 * (1.0 - ease) * layer_scale
    elif motion_kind in ("pan_right_push", "slow_pan_left_to_right"):
        zoom = 1.09 + 0.03 * ease * layer_scale
        tx = (-0.045 + 0.09 * ease) * layer_scale
    elif motion_kind == "settle_on_subject":
        zoom = 1.07 + 0.07 * ease * layer_scale
        tx = (0.03 * (1.0 - ease)) * layer_scale
    elif motion_kind in ("handheld_track", "handheld_closeup", "low_angle_track"):
        zoom = 1.08 + 0.06 * ease * layer_scale
        tx = (-0.025 + 0.05 * ease) * layer_scale + math.sin(t_norm * 11.0 + seed_offset) * 0.004
        ty = math.cos(t_norm * 8.5 + seed_offset) * 0.004
        rot_deg = math.sin(t_norm * 6.0 + seed_offset) * 0.35
    elif motion_kind == "slow_motion_orbit":
        zoom = 1.08 + 0.05 * math.sin(math.pi * t_norm) * layer_scale
        tx = math.sin(math.pi * t_norm) * 0.025 * layer_scale
        rot_deg = (ease - 0.5) * 0.6
    else:
        zoom = 1.03 + 0.04 * ease * layer_scale
        ty = -0.008 * ease * layer_scale

    return (zoom, tx, ty, math.radians(rot_deg))


def render_parallax_gpu(
    src_bgr: np.ndarray,
    bg_soft_bgr: np.ndarray,
    fg_mask: np.ndarray,
    smoke_base: np.ndarray,
    *,
    scene_num: int,
    motion_kind: str,
    particle_kind: str,
    duration_sec: float,
    width: int,
    height: int,
    fps: int,
    out_path: Path,
) -> None:
    """Render 2.5D parallax, atmosphere, particles/radar, and film grain on GPU + NVENC."""
    import moderngl

    mode_map = {"none": 0, "dust": 1, "smoke": 2, "embers": 3, "snow": 4, "underwater": 5, "radar": 6}
    p_mode = mode_map.get(particle_kind, 1)
    total_frames = max(1, int(round(duration_sec * fps)))

    ctx = moderngl.create_standalone_context()
    prog = ctx.program(vertex_shader=PARALLAX_VERT_SHADER, fragment_shader=PARALLAX_FRAG_SHADER)
    quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4")
    vbo = ctx.buffer(quad.tobytes())
    vao = ctx.simple_vertex_array(prog, vbo, "in_pos")

    src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
    bg_rgb = cv2.cvtColor(bg_soft_bgr, cv2.COLOR_BGR2RGB)
    mask_u8 = np.clip(fg_mask.squeeze() * 255.0, 0, 255).astype(np.uint8)
    smoke_u8 = np.clip(smoke_base * 255.0, 0, 255).astype(np.uint8)

    tex_fg = ctx.texture((width, height), 3, src_rgb.tobytes())
    tex_bg = ctx.texture((width, height), 3, bg_rgb.tobytes())
    tex_mask = ctx.texture((width, height), 1, mask_u8.tobytes())
    tex_smoke = ctx.texture((width, height), 1, smoke_u8.tobytes())
    for tx in (tex_fg, tex_bg, tex_mask, tex_smoke):
        tx.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex_smoke.repeat_x = True
    tex_smoke.repeat_y = True

    tex_fg.use(0)
    tex_bg.use(1)
    tex_mask.use(2)
    tex_smoke.use(3)
    prog["u_fg"].value = 0
    prog["u_bg"].value = 1
    prog["u_mask"].value = 2
    prog["u_smoke"].value = 3
    prog["u_res"].value = (float(width), float(height))
    prog["u_particle_mode"].value = p_mode
    prog["u_seed"].value = float(scene_num * 1.73)

    fbo_tex = ctx.texture((width, height), 3)
    fbo = ctx.framebuffer(color_attachments=[fbo_tex])

    ffmpeg = get_ffmpeg_exe()
    tmp_path = out_path.with_suffix(".tmp.mp4")
    enc_args = get_h264_encoder_args(cq=19, cpu_preset="fast", cpu_crf=18)
    proc = subprocess.Popen(
        [
            ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
            "-an", *enc_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    # Pre-allocate buffer for fast GPU readback
    read_buf = bytearray(width * height * 3)
    try:
        fbo.use()
        for idx in range(total_frames):
            t_norm = idx / max(1, total_frames - 1)
            prog["u_cam_bg"].value = _camera_params(t_norm, motion_kind, scene_num * 1.7, 0.65)
            prog["u_cam_fg"].value = _camera_params(t_norm, motion_kind, scene_num * 1.7, 1.22)
            prog["u_time"].value = idx / float(fps)
            prog["u_frame_idx"].value = float(idx)
            vao.render(moderngl.TRIANGLE_STRIP)
            fbo.read_into(read_buf, components=3)
            proc.stdin.write(read_buf)
    finally:
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore")
        ret = proc.wait()
        for res in (fbo, fbo_tex, tex_fg, tex_bg, tex_mask, tex_smoke, vao, vbo, prog, ctx):
            try:
                res.release()
            except Exception:
                pass
        if ret != 0:
            raise RuntimeError(f"FFmpeg GPU pipe failed ({ret}): {stderr[-600:]}")
    tmp_path.replace(out_path)
