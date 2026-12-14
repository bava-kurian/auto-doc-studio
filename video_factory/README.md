# Video Factory Core (`video_factory/`)

Engine and CLI for the automated GPU-accelerated documentary pipeline. See the repository root [README.md](../README.md) for full architecture, installation, CLI flags, and optional environment variables.

## Quick Run

```bash
python create_video.py --topic "Your Documentary Topic" --aspect 9:16 --duration 75
```

## Outputs (`projects/<slug>/output/`)
- `<slug>_final.mp4` — Mastered H.264 (`h264_nvenc` / `libx264`) + AAC MP4
- `<slug>_subtitles.srt` & `<slug>_subtitles.ass` — Whisper-aligned subtitles
- `youtube_metadata.md` & `youtube_metadata.json` — Titles, chapters, tags, and upload checklist
- `pipeline.log` & `cache_manifest.json`
