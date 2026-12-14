"""Generate ready-to-paste YouTube / Shorts titles, chapters, descriptions, hashtags & tags."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common import ProjectPaths, load_config, setup_logging
from subtitles import compute_scene_timeline


def _fmt_mmss(sec: float) -> str:
    s = int(round(max(0.0, sec)))
    return f"{s // 60}:{s % 60:02d}"


def _clamp_title(text: str, limit: int = 96) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" –|-•")
    return cut or text[:limit]


def run(paths: ProjectPaths) -> Path:
    """Create output/youtube_metadata.md and output/youtube_metadata.json for any project."""
    logger = setup_logging("youtube_metadata", paths)
    config = load_config(paths)
    proj = config["project"]
    scenes = config["scenes"]
    timeline = compute_scene_timeline(config)
    yt = config.get("youtube", {})

    title_raw = proj.get("title", paths.slug.replace("_", " ").title()).strip()
    subtitle = proj.get("subtitle", "").strip()
    aspect = proj.get("aspect_ratio", "9:16")
    total_dur = timeline[-1]["timeline_end"] if timeline else 0.0

    base_title = f"{title_raw.title()} ({subtitle})" if subtitle else title_raw.title()
    short_tag = " #Shorts" if aspect == "9:16" and total_dur <= 180.0 else ""

    titles = [
        _clamp_title(f"{title_raw.title()} | True Documentary{f' ({subtitle})' if subtitle else ''}"),
        _clamp_title(f"{base_title} – Cinematic Documentary{short_tag}"),
        _clamp_title(f"How {title_raw.title()} Made History{short_tag}"),
    ]

    chapters = [f"{_fmt_mmss(tl['timeline_start'])} {tl['title'].title()}" for tl in timeline]

    summary = yt.get("hook_summary") or " ".join(s["narration"].strip() for s in scenes[:2])
    hashtags = yt.get("hashtags") or ["#Documentary", "#History", "#TrueStory"]
    if aspect == "9:16" and "#Shorts" not in hashtags:
        hashtags = [*hashtags, "#Shorts"]
    hashtag_line = " ".join(hashtags[:8])

    tags = yt.get("tags") or [
        title_raw.lower(),
        f"{title_raw.lower()} documentary",
        "historical documentary",
        "true story",
        "short documentary",
    ]
    pinned_comment = yt.get("pinned_comment") or f"What stood out to you most about {title_raw.title()}?"

    description = "\n".join(
        [
            summary.strip(),
            "",
            "Chapters:",
            *chapters,
            "",
            "Note: Visuals and narration include AI-assisted reconstructions created for educational storytelling.",
            "",
            hashtag_line,
        ]
    )

    md_content = f"""# YouTube Upload Kit – {base_title}

- **Video File**: `{paths.output_dir / f"{paths.slug}_final.mp4"}`
- **Subtitle File**: `{paths.output_dir / f"{paths.slug}_subtitles.srt"}`
- **Format**: `{proj['width']}x{proj['height']}` (`{aspect}`, `{proj['fps']} FPS`, `{total_dur:.1f}s`)

---

## Title Options
1. `{titles[0]}`
2. `{titles[1]}`
3. `{titles[2]}`

---

## Description (Copy & Paste)

```text
{description}
```

---

## Hashtags
`{' '.join(hashtags)}`

## Tags
```text
{', '.join(tags)}
```

## Pinned Comment Idea
> {pinned_comment}

## Studio Settings Checklist
- **Shorts / Format**: {'Vertical 9:16 under 3m (eligible for YouTube Shorts)' if aspect == '9:16' else 'Standard 16:9 / 1:1 upload'}
- **Altered or synthetic content**: **Yes** (AI-generated/assisted visuals & narration)
- **Subtitles**: Upload `{paths.slug}_subtitles.srt` (English)
- **Audience**: Not made for kids
"""

    md_path = paths.output_dir / "youtube_metadata.md"
    md_path.write_text(md_content, encoding="utf-8")

    json_path = paths.output_dir / "youtube_metadata.json"
    json_path.write_text(
        json.dumps(
            {
                "titles": titles,
                "description": description,
                "chapters": chapters,
                "hashtags": hashtags,
                "tags": tags,
                "pinned_comment": pinned_comment,
                "duration_sec": round(total_dur, 2),
                "aspect_ratio": aspect,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Generated YouTube upload kit -> %s", md_path)
    return md_path
