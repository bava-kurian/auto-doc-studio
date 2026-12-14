"""Shared paths, environment, logging, retries, FFmpeg discovery, and validation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

import cv2
from dotenv import load_dotenv
from PIL import Image

T = TypeVar("T")
_MANIFEST_LOCK = threading.Lock()

FACTORY_ROOT = Path(__file__).resolve().parent.parent
SHARED_FONTS_DIR = FACTORY_ROOT / "assets" / "fonts"
PROJECTS_DIR = FACTORY_ROOT / "projects"

ASPECT_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved workspace layout for a single video project."""

    slug: str
    root: Path
    config_path: Path
    images_dir: Path
    video_dir: Path
    audio_dir: Path
    fonts_dir: Path
    output_dir: Path
    cache_manifest_path: Path

    @classmethod
    def for_slug(cls, slug: str) -> "ProjectPaths":
        clean_slug = slugify(slug)
        root = PROJECTS_DIR / clean_slug
        return cls(
            slug=clean_slug,
            root=root,
            config_path=root / "config" / "scenes.json",
            images_dir=root / "assets" / "images",
            video_dir=root / "assets" / "video",
            audio_dir=root / "assets" / "audio",
            fonts_dir=root / "assets" / "fonts",
            output_dir=root / "output",
            cache_manifest_path=root / "output" / "cache_manifest.json",
        )

    def ensure_dirs(self) -> None:
        for d in (
            self.config_path.parent,
            self.images_dir,
            self.video_dir,
            self.audio_dir,
            self.fonts_dir,
            self.output_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def slugify(text: str) -> str:
    """Convert any topic or name into a clean filesystem-safe slug."""
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (s[:48] or "untitled_video").strip("_")


def load_environment(project_dir: Path | None = None) -> None:
    """Load factory .env and optional project-level .env."""
    factory_env = FACTORY_ROOT / ".env"
    if factory_env.exists():
        load_dotenv(dotenv_path=factory_env, override=False)
    if project_dir:
        proj_env = project_dir / ".env"
        if proj_env.exists():
            load_dotenv(dotenv_path=proj_env, override=True)


def setup_logging(name: str, paths: ProjectPaths | None = None) -> logging.Logger:
    """Configure console + optional project-specific file logger."""
    load_environment(paths.root if paths else None)
    if paths:
        paths.ensure_dirs()

    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logger_name = f"{name}.{paths.slug}" if paths else name
    logger = logging.getLogger(logger_name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if paths:
        fh = logging.FileHandler(paths.output_dir / "pipeline.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def get_ffmpeg_exe() -> str:
    """Locate ffmpeg executable on PATH or via imageio-ffmpeg."""
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    raise RuntimeError("FFmpeg executable not found. Install FFmpeg or `imageio-ffmpeg`.")


def ensure_ffmpeg_on_path(paths: ProjectPaths | None = None) -> str:
    """Expose a `ffmpeg` / `ffmpeg.exe` binary on PATH for Whisper and pydub."""
    exe = get_ffmpeg_exe()
    exe_path = Path(exe)
    bin_dir = str(exe_path.parent)
    cur_path = os.environ.get("PATH", "")
    if bin_dir not in cur_path.split(os.pathsep):
        os.environ["PATH"] = bin_dir + os.pathsep + cur_path

    if exe_path.name.lower() not in ("ffmpeg", "ffmpeg.exe"):
        shim_base = (paths.output_dir if paths else FACTORY_ROOT / ".cache") / ".bin"
        shim_base.mkdir(parents=True, exist_ok=True)
        shim = shim_base / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not shim.exists():
            shutil.copy2(exe_path, shim)
        if str(shim_base) not in os.environ["PATH"].split(os.pathsep):
            os.environ["PATH"] = str(shim_base) + os.pathsep + os.environ["PATH"]
        return str(shim)
    return exe


def load_config(paths: ProjectPaths) -> dict[str, Any]:
    """Load scenes.json for the given project."""
    if not paths.config_path.exists():
        raise FileNotFoundError(f"Storyboard config not found: {paths.config_path}")
    with paths.config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def filter_scenes(
    config: dict[str, Any], scene_filter: str | None = None
) -> list[dict[str, Any]]:
    """Return all scenes or a single matching scene by number or id."""
    scenes = config.get("scenes", [])
    if not scene_filter:
        return scenes
    key = scene_filter.strip().lower()
    matched = [
        s for s in scenes if s["id"].lower() == key or str(s["scene_number"]) == key
    ]
    if not matched:
        valid = ", ".join(f"{s['scene_number']}/{s['id']}" for s in scenes)
        raise ValueError(f"Unknown scene '{scene_filter}'. Expected one of: {valid}")
    return matched


def has_credential(env_var: str) -> bool:
    val = os.getenv(env_var, "").strip()
    return bool(val and not val.startswith("your_"))


def check_credentials(names: list[str], logger: logging.Logger) -> dict[str, bool]:
    status = {name: has_credential(name) for name in names}
    avail = [k for k, v in status.items() if v]
    if avail:
        logger.info("Detected API credentials: %s", ", ".join(avail))
    else:
        logger.info(
            "No cloud API credentials set for [%s]; local/free backend will be used.",
            ", ".join(names),
        )
    return status


def retry_call(
    fn: Callable[[], T],
    *,
    retries: int = 4,
    base_delay: float = 2.0,
    max_delay: float = 45.0,
    logger: logging.Logger | None = None,
    operation_name: str = "operation",
) -> T:
    """Retry callable with exponential backoff and 429 rate-limit awareness."""
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_rate = "429" in msg or "rate" in msg or "quota" in msg
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)) * (2.0 if is_rate else 1.0))
            if attempt == retries:
                break
            if logger:
                logger.warning(
                    "%s failed (attempt %d/%d): %s. Retrying in %.1fs...",
                    operation_name,
                    attempt,
                    retries,
                    exc,
                    delay,
                )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def load_cache_manifest(paths: ProjectPaths) -> dict[str, Any]:
    with _MANIFEST_LOCK:
        if paths.cache_manifest_path.exists():
            try:
                with paths.cache_manifest_path.open("r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}


def save_cache_manifest(paths: ProjectPaths, manifest: dict[str, Any]) -> None:
    with _MANIFEST_LOCK:
        paths.ensure_dirs()
        existing = {}
        if paths.cache_manifest_path.exists():
            try:
                with paths.cache_manifest_path.open("r", encoding="utf-8") as f:
                    existing = json.load(f)
            except Exception:
                existing = {}
        for section, data in manifest.items():
            if isinstance(data, dict) and isinstance(existing.get(section), dict):
                existing[section].update(data)
            else:
                existing[section] = data
        with paths.cache_manifest_path.open("w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2)


def validate_image_file(path: Path, min_w: int = 256, min_h: int = 256) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            w, h = img.size
            return w >= min_w and h >= min_h
    except Exception:
        return False


def validate_video_file(path: Path, min_duration_sec: float = 1.0) -> dict[str, Any] | None:
    if not path.exists() or path.stat().st_size < 4096:
        return None
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return None
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, frame = cap.read()
        if not ok or frame is None or width <= 0 or height <= 0 or fps <= 0:
            return None
        dur = frame_count / fps
        if dur < min_duration_sec:
            return None
        return {
            "path": str(path),
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frames": frame_count,
            "duration_sec": round(dur, 3),
        }
    finally:
        cap.release()


def validate_audio_file(path: Path, min_duration_sec: float = 0.25) -> float | None:
    if not path.exists() or path.stat().st_size < 512:
        return None
    try:
        import soundfile as sf

        info = sf.info(str(path))
        if info.duration >= min_duration_sec:
            return float(info.duration)
    except Exception:
        pass
    try:
        ffmpeg = get_ffmpeg_exe()
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            return None
        from pydub import AudioSegment

        ensure_ffmpeg_on_path()
        dur = len(AudioSegment.from_file(str(path))) / 1000.0
        return dur if dur >= min_duration_sec else None
    except Exception:
        return None


def resolve_font_path(paths: ProjectPaths | None = None, bold: bool = True) -> str:
    preferred = (
        ["georgiab.ttf", "arialbd.ttf", "segoeuib.ttf", "georgia.ttf", "arial.ttf"]
        if bold
        else ["georgia.ttf", "arial.ttf", "segoeui.ttf"]
    )
    candidates: list[Path] = []
    if paths:
        candidates.append(paths.fonts_dir)
    candidates.extend([SHARED_FONTS_DIR, Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts")])
    for folder in candidates:
        if not folder.exists():
            continue
        for name in preferred:
            f = folder / name
            if f.exists():
                return str(f)
        for ttf in folder.rglob("*.ttf"):
            return str(ttf)
    return ""


def resolve_fonts_dir(paths: ProjectPaths | None = None) -> Path:
    if paths and any(paths.fonts_dir.glob("*.ttf")):
        return paths.fonts_dir
    return SHARED_FONTS_DIR
