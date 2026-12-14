"""Generic Stage 1: Generate or normalize reference images for any project & aspect ratio."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

from common import (
    ProjectPaths,
    check_credentials,
    filter_scenes,
    has_credential,
    load_cache_manifest,
    load_config,
    prompt_hash,
    retry_call,
    save_cache_manifest,
    setup_logging,
    validate_image_file,
)


def build_full_image_prompt(scene: dict[str, Any], consistency: dict[str, Any], aspect: str) -> str:
    """Combine scene prompt with generic subject/environment/style consistency anchors."""
    anchors = [
        scene["image_prompt"].strip(),
        f"Subject consistency: {consistency.get('subject_anchor', '')}.",
        f"Environment & details: {consistency.get('environment_anchor', '')}.",
        f"Style: {consistency.get('style_anchor', '')}, {aspect} framing.",
        f"Avoid: {consistency.get('negative_prompt', '')}.",
    ]
    return " ".join(p for p in anchors if p.strip())


def normalize_image(path: Path, width: int, height: int) -> None:
    """Resize/crop cleanly to target project dimensions as RGB PNG."""
    with Image.open(path) as img:
        fitted = ImageOps.fit(img.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
        fitted.save(path, format="PNG", optimize=True)


def _openai_size(aspect: str, model: str) -> str:
    if aspect == "16:9":
        return "1536x1024" if model == "gpt-image-1" else "1792x1024"
    if aspect == "1:1":
        return "1024x1024"
    return "1024x1536" if model == "gpt-image-1" else "1024x1792"


def _fal_size(aspect: str) -> str:
    return {"16:9": "landscape_16_9", "1:1": "square_hd"}.get(aspect, "portrait_16_9")


def generate_via_openai(prompt: str, aspect: str, out_path: Path) -> None:
    from openai import OpenAI

    client = OpenAI()
    model = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1")
    resp = client.images.generate(
        model=model,
        prompt=prompt,
        size=_openai_size(aspect, model),
        n=1,
    )
    item = resp.data[0]
    if getattr(item, "b64_json", None):
        out_path.write_bytes(base64.b64decode(item.b64_json))
    elif getattr(item, "url", None):
        r = requests.get(item.url, timeout=120)
        r.raise_for_status()
        out_path.write_bytes(r.content)
    else:
        raise RuntimeError("OpenAI response had neither b64_json nor url.")


def generate_via_fal(prompt: str, aspect: str, out_path: Path) -> None:
    import fal_client

    model = os.getenv("FAL_IMAGE_MODEL", "fal-ai/flux-pro/v1.1")
    result = fal_client.subscribe(
        model,
        arguments={
            "prompt": prompt,
            "image_size": _fal_size(aspect),
            "num_images": 1,
            "safety_tolerance": "3",
        },
    )
    r = requests.get(result["images"][0]["url"], timeout=120)
    r.raise_for_status()
    out_path.write_bytes(r.content)


def generate_via_replicate(prompt: str, aspect: str, out_path: Path) -> None:
    import replicate

    output = replicate.run(
        os.getenv("REPLICATE_IMAGE_MODEL", "black-forest-labs/flux-1.1-pro"),
        input={"prompt": prompt, "aspect_ratio": aspect, "output_format": "png"},
    )
    url = output[0] if isinstance(output, (list, tuple)) else str(output)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    out_path.write_bytes(r.content)


def generate_via_diffusers(prompt: str, negative: str, aspect: str, out_path: Path) -> None:
    import torch
    from diffusers import AutoPipelineForText2Image

    if not torch.cuda.is_available():
        raise RuntimeError("Local diffusers image generation requires a CUDA GPU.")
    w, h = {"16:9": (1344, 768), "1:1": (1024, 1024)}.get(aspect, (768, 1344))
    pipe = AutoPipelineForText2Image.from_pretrained(
        os.getenv("LOCAL_IMAGE_MODEL", "stabilityai/stable-diffusion-xl-base-1.0"),
        torch_dtype=torch.float16,
        variant="fp16",
    ).to("cuda")
    pipe(
        prompt=prompt,
        negative_prompt=negative,
        width=w,
        height=h,
        num_inference_steps=30,
        guidance_scale=7.0,
    ).images[0].save(out_path)


def select_backend(requested: str, logger) -> str:
    if requested != "auto":
        return requested
    if has_credential("FAL_KEY"):
        return "fal"
    if has_credential("OPENAI_API_KEY"):
        return "openai"
    if has_credential("REPLICATE_API_TOKEN"):
        return "replicate"
    try:
        import torch

        if torch.cuda.is_available():
            return "diffusers"
    except Exception:
        pass
    logger.info("Using local_cache image backend (no cloud image API key configured).")
    return "local_cache"


def run(
    paths: ProjectPaths,
    *,
    scene_filter: str | None = None,
    backend: str | None = None,
    force: bool = False,
) -> list[Path]:
    logger = setup_logging("generate_images", paths)
    paths.ensure_dirs()
    config = load_config(paths)
    proj = config["project"]
    width, height = int(proj["width"]), int(proj["height"])
    aspect = proj.get("aspect_ratio", "9:16")
    consistency = config.get("consistency", {})
    scenes = filter_scenes(config, scene_filter)

    check_credentials(["OPENAI_API_KEY", "FAL_KEY", "REPLICATE_API_TOKEN", "HF_TOKEN"], logger)
    chosen = select_backend(backend or os.getenv("IMAGE_BACKEND", "auto"), logger)
    logger.info("Image backend: %s (%dx%d %s)", chosen, width, height, aspect)

    manifest = load_cache_manifest(paths)
    img_cache = manifest.setdefault("images", {})
    results: list[Path] = []

    for scene in scenes:
        scene_id = scene["id"]
        out_path = paths.images_dir / f"{scene_id}.png"
        full_prompt = build_full_image_prompt(scene, consistency, aspect)
        p_hash = prompt_hash(f"{full_prompt}|{width}x{height}")

        cached = img_cache.get(scene_id, {})
        is_valid = validate_image_file(out_path)
        if not force and is_valid and (cached.get("prompt_hash") == p_hash or chosen == "local_cache"):
            normalize_image(out_path, width, height)
            logger.info("[CACHE HIT] %s -> %s", scene_id, out_path.name)
            results.append(out_path)
            continue

        if chosen == "local_cache":
            if is_valid:
                normalize_image(out_path, width, height)
                img_cache[scene_id] = {"prompt_hash": p_hash, "backend": "local_cache", "path": str(out_path)}
                save_cache_manifest(paths, manifest)
                results.append(out_path)
                continue
            raise FileNotFoundError(
                f"Missing image for {scene_id} at {out_path}. "
                "Generate scene images first or configure FAL_KEY / OPENAI_API_KEY / REPLICATE_API_TOKEN."
            )

        logger.info("Generating image %s (%s) via %s...", scene_id, scene["title"], chosen)

        def _invoke() -> None:
            if chosen == "openai":
                generate_via_openai(full_prompt, aspect, out_path)
            elif chosen == "fal":
                generate_via_fal(full_prompt, aspect, out_path)
            elif chosen == "replicate":
                generate_via_replicate(full_prompt, aspect, out_path)
            elif chosen == "diffusers":
                generate_via_diffusers(full_prompt, consistency.get("negative_prompt", ""), aspect, out_path)
            else:
                raise ValueError(f"Unsupported image backend: {chosen}")

        retry_call(_invoke, logger=logger, operation_name=f"Image[{scene_id}]")
        normalize_image(out_path, width, height)
        if not validate_image_file(out_path, width, height):
            raise RuntimeError(f"Generated image failed validation: {out_path}")

        img_cache[scene_id] = {"prompt_hash": p_hash, "backend": chosen, "path": str(out_path)}
        save_cache_manifest(paths, manifest)
        logger.info("Saved & validated %s", out_path.name)
        results.append(out_path)

    return results
