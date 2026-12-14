"""Unified CLI entry point for generating any documentary or short-form video."""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FACTORY_ROOT = Path(__file__).resolve().parent
ENGINE_DIR = FACTORY_ROOT / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import assemble_video
import generate_images
import generate_music
import generate_videos
import generate_voice
import storyboard
import subtitles
import youtube_metadata
from common import ProjectPaths, setup_logging, slugify


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated Documentary Video Factory: produce a complete MP4 + subtitles + YouTube kit from any topic or storyboard."
    )
    parser.add_argument("--topic", help="Video topic/prompt (creates storyboard if scenes.json does not exist).")
    parser.add_argument("--project", help="Project folder slug under projects/ (defaults to slugified --topic).")
    parser.add_argument("--aspect", choices=["9:16", "16:9", "1:1"], default="9:16", help="Video aspect ratio.")
    parser.add_argument("--duration", type=float, default=75.0, help="Target duration in seconds (default: 75).")
    parser.add_argument("--scenes", type=int, default=7, help="Number of scenes when generating a new storyboard.")
    parser.add_argument("--mood", choices=["emotional_orchestral", "inspiring", "dramatic", "somber", "mystery"], default="emotional_orchestral")
    parser.add_argument("--style", default="35mm historical documentary film still, natural dramatic lighting, shallow depth of field, photorealistic")
    parser.add_argument("--scene", help="Regenerate only one scene (e.g. 5 or scene_05).")
    parser.add_argument("--force", action="store_true", help="Ignore cache and regenerate assets.")
    parser.add_argument("--force-storyboard", action="store_true", help="Overwrite existing config/scenes.json.")
    parser.add_argument("--init-only", action="store_true", help="Only create/validate scenes.json and directories.")
    parser.add_argument("--image-backend", default=None, help="Override IMAGE_BACKEND.")
    parser.add_argument("--video-backend", default=None, help="Override VIDEO_BACKEND.")
    parser.add_argument("--voice-backend", default=None, help="Override VOICE_BACKEND.")
    parser.add_argument("--music-backend", default=None, help="Override MUSIC_BACKEND.")
    parser.add_argument("--no-whisper", action="store_true", help="Skip Whisper and use proportional audio timing.")
    parser.add_argument("--no-subtitles", action="store_true", help="Skip burning ASS subtitles.")
    args = parser.parse_args()

    slug = args.project or (slugify(args.topic) if args.topic else "")
    if not slug:
        parser.error("Provide either --project <slug> or --topic '<your topic>'.")

    paths = ProjectPaths.for_slug(slug)
    paths.ensure_dirs()
    logger = setup_logging("create_video", paths)
    logger.info("=== Video Factory Start: project=%s ===", paths.slug)

    if args.topic or args.force_storyboard or not paths.config_path.exists():
        topic_str = args.topic or slug.replace("_", " ")
        storyboard.generate_storyboard(
            paths,
            topic_str,
            aspect=args.aspect,
            target_duration=args.duration,
            num_scenes=args.scenes,
            style=args.style,
            mood=args.mood,
            force=args.force_storyboard,
        )

    if args.init_only:
        logger.info("Initialized project workspace at %s", paths.root)
        return

    t0 = time.perf_counter()
    generate_images.run(paths, scene_filter=args.scene, backend=args.image_backend, force=args.force)

    # Run GPU video generation, parallel TTS narration, and orchestral/Foley synthesis concurrently
    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_vid = pool.submit(
            generate_videos.run, paths, scene_filter=args.scene, backend=args.video_backend, force=args.force
        )
        fut_vox = pool.submit(
            generate_voice.run, paths, scene_filter=args.scene, backend=args.voice_backend, force=args.force
        )
        fut_mus = pool.submit(
            generate_music.run, paths, backend=args.music_backend, force=args.force
        )
        fut_vid.result()
        fut_vox.result()
        fut_mus.result()

    subtitles.run(paths, use_whisper=not args.no_whisper)
    final_mp4 = assemble_video.run(paths, burn_subtitles=not args.no_subtitles)
    yt_md = youtube_metadata.run(paths)

    logger.info("=== Video Factory Complete in %.1fs ===", time.perf_counter() - t0)
    logger.info("Final Video : %s", final_mp4)
    logger.info("YouTube Kit : %s", yt_md)


if __name__ == "__main__":
    main()
