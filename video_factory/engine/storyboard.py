"""Topic-to-Storyboard generator and schema validator for any documentary topic."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from common import (
    ASPECT_RESOLUTIONS,
    ProjectPaths,
    has_credential,
    load_environment,
    retry_call,
    setup_logging,
)

STORYBOARD_SCHEMA_GUIDE = """
Return ONLY valid JSON matching this schema:
{
  "project": {
    "title": "UPPERCASE VIDEO TITLE",
    "subtitle": "Optional subtitle or dates",
    "topic": "Short topic summary",
    "mood": "emotional_orchestral | inspiring | dramatic | somber | mystery",
    "voice": {
      "style": "warm_storyteller | dramatic_suspense | british_documentary | inspiring_epic | mystery_investigative | calm_female | british_female"
    },
    "width": 1080,
    "height": 1920,
    "fps": 30,
    "aspect_ratio": "9:16",
    "transition_duration": 0.6,
    "ending_archival_grade": true
  },
  "consistency": {
    "subject_anchor": "Detailed recurring visual description of main subject(s) across scenes",
    "environment_anchor": "Period-accurate clothing, architecture, lighting, props",
    "style_anchor": "35mm documentary cinema, natural dramatic lighting, photorealistic",
    "negative_prompt": "cartoon, anime, CGI plastic, extra limbs, distorted faces, watermark, embedded text"
  },
  "youtube": {
    "hook_summary": "2-3 sentence engaging YouTube description summary",
    "hashtags": ["#History", "#Documentary", "#Shorts"],
    "tags": ["topic keyword 1", "topic keyword 2"],
    "pinned_comment": "Engaging question for viewers"
  },
  "scenes": [
    {
      "id": "scene_01",
      "scene_number": 1,
      "title": "SHORT CHAPTER TITLE",
      "duration_sec": 7.0,
      "narration": "1-2 concise documentary sentences (fits inside duration_sec).",
      "on_screen_text": {
        "primary": "Optional short title or year",
        "secondary": "Optional subtitle",
        "is_title_card": true,
        "start_offset": 0.8,
        "end_offset": 6.0
      },
      "image_prompt": "Photorealistic scene description without embedded text.",
      "video_prompt": "Cinematic camera movement and subtle realistic subject motion.",
      "camera_motion": "dolly_in | pan_right_push | handheld_track | slow_pan_left_to_right | low_angle_track | slow_motion_orbit | gradual_pullback | slow_pullback_sunset",
      "slow_motion_factor": 1.0,
      "ambience": "desert_wind | gentle_camp | camp_activity | military_parade | battlefield_distant | warm_evening | sunset_finale | ocean_waves | city_rain | forest_breeze | laboratory_hum",
      "particles": "dust | smoke | embers | snow | none",
      "video_segments": [
        {
          "segment_id": "scene_01_seg_01",
          "duration_sec": 7.0,
          "camera_motion": "dolly_in",
          "motion_prompt": "Slow dolly-in..."
        }
      ]
    }
  ]
}
Keep each video_segment duration between 5.0 and 9.5 seconds; split scenes > 10s into 2 segments.
Ensure narration word count fits naturally inside (duration_sec - 1.5) seconds (~2.4 words/sec).
"""


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    return json.loads(cleaned)


def _generate_via_openai(
    topic: str, aspect: str, width: int, height: int, target_dur: float, num_scenes: int, style: str
) -> dict[str, Any]:
    from openai import OpenAI

    client = OpenAI()
    model = os.getenv("OPENAI_TEXT_MODEL", "gpt-4o-mini")
    prompt = (
        f"Create a {num_scenes}-scene cinematic documentary storyboard about: {topic}\n"
        f"Target total duration: ~{target_dur:.0f}s. Aspect ratio: {aspect} ({width}x{height}). "
        f"Visual style: {style}.\n\n{STORYBOARD_SCHEMA_GUIDE}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are an award-winning documentary director and cinematographer."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.7,
    )
    return json.loads(resp.choices[0].message.content)


def _generate_via_gemini(
    topic: str, aspect: str, width: int, height: int, target_dur: float, num_scenes: int, style: str
) -> dict[str, Any]:
    import google.generativeai as genai

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(os.getenv("GEMINI_TEXT_MODEL", "gemini-2.0-flash"))
    prompt = (
        f"Create a {num_scenes}-scene cinematic documentary storyboard about: {topic}\n"
        f"Target total duration: ~{target_dur:.0f}s. Aspect ratio: {aspect} ({width}x{height}). "
        f"Visual style: {style}.\n\n{STORYBOARD_SCHEMA_GUIDE}"
    )
    resp = model.generate_content(prompt)
    return _extract_json_block(resp.text)


def _build_offline_template(
    topic: str, aspect: str, width: int, height: int, target_dur: float, num_scenes: int, style: str, mood: str
) -> dict[str, Any]:
    """Deterministic offline storyboard scaffold when no LLM API key is configured."""
    num_scenes = max(3, min(12, num_scenes))
    per_dur = round(target_dur / num_scenes, 1)
    arc = [
        ("THE OPENING HOOK", "dolly_in", "desert_wind", f"A dramatic establishing visual introducing {topic}.", f"Imagine the untold story of {topic}."),
        ("THE BEGINNING", "pan_right_push", "gentle_camp", f"Early historical setting and origins of {topic}.", f"It began in remarkable circumstances that few could have predicted."),
        ("THE TURNING POINT", "handheld_track", "camp_activity", f"Intimate documentary view of {topic} in motion.", f"Soon, events unfolded that would change everything."),
        ("THE CHALLENGE", "slow_pan_left_to_right", "forest_breeze", f"Dramatic build-up showing the scale and tension surrounding {topic}.", f"Facing extraordinary odds, every moment carried lasting weight."),
        ("THE DEFINING MOMENT", "low_angle_track", "battlefield_distant", f"Epic centerpiece visual capturing the climax of {topic}.", f"At the decisive hour, courage and determination shaped history."),
        ("THE IMPACT", "slow_motion_orbit", "warm_evening", f"Warm golden-hour reflection on the legacy of {topic}.", f"What remained was far greater than a single chapter in time."),
        ("THE LEGACY", "slow_pullback_sunset", "sunset_finale", f"Poetic silhouette and timeless archival tribute to {topic}.", f"An unforgettable story. Remembered for generations."),
    ]

    scenes: list[dict[str, Any]] = []
    for i in range(num_scenes):
        title, motion, amb, img_p, narr = arc[i % len(arc)]
        s_dur = max(5.0, per_dur)
        segs = []
        if s_dur > 10.0:
            half = round(s_dur / 2.0, 2)
            segs = [
                {"segment_id": f"scene_{i+1:02d}_seg_01", "duration_sec": half, "camera_motion": motion, "motion_prompt": f"{motion} establishing movement for {topic}"},
                {"segment_id": f"scene_{i+1:02d}_seg_02", "duration_sec": round(s_dur - half, 2), "camera_motion": "slow_push_detail", "motion_prompt": f"Detailed cinematic close-up for {topic}"},
            ]
        else:
            segs = [
                {"segment_id": f"scene_{i+1:02d}_seg_01", "duration_sec": s_dur, "camera_motion": motion, "motion_prompt": f"{motion} movement for {topic}"}
            ]

        ost: dict[str, Any] = {"primary": "", "secondary": "", "is_title_card": False, "start_offset": 0.0, "end_offset": 0.0}
        if i == 0:
            ost = {"primary": topic.upper()[:38], "secondary": "", "is_title_card": True, "start_offset": 0.8, "end_offset": min(5.5, s_dur - 0.5)}
        elif i == num_scenes - 1:
            ost = {"primary": topic.upper()[:38], "secondary": "A True Documentary Story", "is_title_card": True, "start_offset": max(1.0, s_dur * 0.28), "end_offset": s_dur - 0.8}

        scenes.append(
            {
                "id": f"scene_{i+1:02d}",
                "scene_number": i + 1,
                "title": title,
                "duration_sec": s_dur,
                "narration": narr,
                "on_screen_text": ost,
                "image_prompt": f"{img_p} {style}.",
                "video_prompt": f"{motion} cinematic camera move, subtle realistic environmental motion.",
                "camera_motion": motion,
                "slow_motion_factor": 0.85 if i >= num_scenes - 2 else 1.0,
                "ambience": amb,
                "particles": "dust" if i in (0, 4) else ("embers" if i == num_scenes - 1 else "dust"),
                "video_segments": segs,
            }
        )

    return {
        "project": {
            "title": topic.upper(),
            "subtitle": "",
            "topic": topic,
            "mood": mood,
            "voice": {
                "style": {
                    "emotional_orchestral": "warm_storyteller",
                    "dramatic": "dramatic_suspense",
                    "somber": "british_documentary",
                    "inspiring": "inspiring_epic",
                    "mystery": "mystery_investigative",
                }.get(mood, "warm_storyteller")
            },
            "width": width,
            "height": height,
            "fps": 30,
            "aspect_ratio": aspect,
            "transition_duration": 0.6,
            "ending_archival_grade": True,
        },
        "consistency": {
            "subject_anchor": f"Photorealistic historically grounded depiction of {topic}",
            "environment_anchor": "Authentic period details, natural atmospheric lighting",
            "style_anchor": style,
            "negative_prompt": "cartoon, anime, plastic CGI, extra limbs, distorted faces, watermark, embedded text",
        },
        "youtube": {
            "hook_summary": f"Discover the remarkable story of {topic} in this automated cinematic documentary.",
            "hashtags": ["#Documentary", "#History", "#TrueStory", "#Shorts" if aspect == "9:16" else "#Storytelling"],
            "tags": [topic, f"{topic} story", f"{topic} documentary", "history", "true story"],
            "pinned_comment": f"What part of {topic} surprised you the most?",
        },
        "scenes": scenes,
    }


def normalize_storyboard(
    config: dict[str, Any], aspect: str | None = None, fps: int | None = None
) -> dict[str, Any]:
    """Ensure required defaults, segment lists, and aspect resolution consistency."""
    proj = config.setdefault("project", {})
    chosen_aspect = aspect or proj.get("aspect_ratio", "9:16")
    if chosen_aspect in ASPECT_RESOLUTIONS:
        w, h = ASPECT_RESOLUTIONS[chosen_aspect]
    else:
        w, h = int(proj.get("width", 1080)), int(proj.get("height", 1920))
    proj["aspect_ratio"] = chosen_aspect
    proj["width"] = w
    proj["height"] = h
    proj["fps"] = int(fps or proj.get("fps", 30))
    proj.setdefault("transition_duration", 0.6)
    proj.setdefault("mood", "emotional_orchestral")
    proj.setdefault("ending_archival_grade", True)

    cons = config.setdefault("consistency", {})
    cons.setdefault("subject_anchor", cons.get("character_cub", "Photorealistic consistent subject"))
    cons.setdefault("environment_anchor", cons.get("soldiers", "Authentic period environment and clothing"))
    cons.setdefault("style_anchor", "35mm cinematic documentary photography, natural dramatic lighting, photorealistic")
    cons.setdefault("negative_prompt", "cartoon, teddy bear, extra limbs, watermark, embedded text")

    for idx, scene in enumerate(config.get("scenes", []), start=1):
        scene.setdefault("scene_number", idx)
        scene.setdefault("id", f"scene_{idx:02d}")
        scene.setdefault("duration_sec", 8.0)
        scene.setdefault("camera_motion", "dolly_in")
        scene.setdefault("slow_motion_factor", 1.0)
        scene.setdefault("ambience", "gentle_camp")
        scene.setdefault("particles", "dust")
        if not scene.get("video_segments"):
            dur = float(scene["duration_sec"])
            if dur > 10.0:
                h_dur = round(dur / 2.0, 2)
                scene["video_segments"] = [
                    {"segment_id": f"{scene['id']}_seg_01", "duration_sec": h_dur, "camera_motion": scene["camera_motion"], "motion_prompt": scene.get("video_prompt", scene["image_prompt"])},
                    {"segment_id": f"{scene['id']}_seg_02", "duration_sec": round(dur - h_dur, 2), "camera_motion": "slow_push_detail", "motion_prompt": scene.get("video_prompt", scene["image_prompt"])},
                ]
            else:
                scene["video_segments"] = [
                    {"segment_id": f"{scene['id']}_seg_01", "duration_sec": dur, "camera_motion": scene["camera_motion"], "motion_prompt": scene.get("video_prompt", scene["image_prompt"])}
                ]
    return config


def generate_storyboard(
    paths: ProjectPaths,
    topic: str,
    *,
    aspect: str = "9:16",
    target_duration: float = 75.0,
    num_scenes: int = 7,
    style: str = "35mm historical documentary film still, natural dramatic lighting, shallow depth of field, photorealistic",
    mood: str = "emotional_orchestral",
    force: bool = False,
) -> dict[str, Any]:
    """Generate and save config/scenes.json for a topic (or load existing if cached)."""
    load_environment(paths.root)
    logger = setup_logging("storyboard", paths)
    paths.ensure_dirs()

    if paths.config_path.exists() and not force:
        logger.info("Using existing storyboard config: %s", paths.config_path)
        with paths.config_path.open("r", encoding="utf-8") as f:
            cfg = normalize_storyboard(json.load(f), aspect=aspect)
        paths.config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return cfg

    w, h = ASPECT_RESOLUTIONS.get(aspect, (1080, 1920))
    cfg: dict[str, Any]

    if has_credential("OPENAI_API_KEY"):
        logger.info("Generating storyboard for '%s' via OpenAI...", topic)
        cfg = retry_call(
            lambda: _generate_via_openai(topic, aspect, w, h, target_duration, num_scenes, style),
            logger=logger,
            operation_name="Storyboard[OpenAI]",
        )
    elif has_credential("GEMINI_API_KEY") or has_credential("GOOGLE_API_KEY"):
        logger.info("Generating storyboard for '%s' via Gemini...", topic)
        cfg = retry_call(
            lambda: _generate_via_gemini(topic, aspect, w, h, target_duration, num_scenes, style),
            logger=logger,
            operation_name="Storyboard[Gemini]",
        )
    else:
        logger.info(
            "No OPENAI_API_KEY / GEMINI_API_KEY set; creating structured storyboard scaffold for '%s'.",
            topic,
        )
        cfg = _build_offline_template(topic, aspect, w, h, target_duration, num_scenes, style, mood)

    cfg = normalize_storyboard(cfg, aspect=aspect)
    paths.config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    logger.info("Saved storyboard -> %s (%d scenes)", paths.config_path, len(cfg["scenes"]))
    return cfg
