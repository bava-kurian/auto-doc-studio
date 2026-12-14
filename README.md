# AI Documentary Video Factory

A fast, GPU-accelerated, topic-agnostic Python pipeline for producing **cinematic documentaries and vertical/landscape short-form videos** (`9:16`, `16:9`, or `1:1`) from a single prompt or CLI command—complete with consistent global narration, procedural orchestral & Foley sound design, Whisper-synchronized subtitles, and YouTube upload kits.

---

## Key Features

- **Generic Multi-Project Architecture**: Every topic lives cleanly under `video_factory/projects/<slug>/` with isolated `config/`, `assets/`, and `output/`.
- **Single-Prompt Antigravity Skill**: [`.agents/skills/create-documentary-video/SKILL.md`](.agents/skills/create-documentary-video/SKILL.md) lets you create an entire documentary with a single prompt (e.g., *"Create a 9:16 documentary about Vasily Arkhipov"*).
- **Content-Adaptive Narrator Voices**: Automatically selects the narrator voice, pacing, and tone based on the story's `mood` or explicit `project.voice` / per-scene `voice` settings (`warm_storyteller`, `dramatic_suspense`, `british_documentary`, `inspiring_epic`, `mystery_investigative`, `calm_female`, `british_female`), mastered through FFmpeg broadcast EQ, compression, and `-16 LUFS` loudness normalization.
- **GPU-Accelerated Rendering (`ModernGL` + `NVENC`)**:
  - Single-pass OpenGL fragment shader (`video_factory/engine/gpu_accel.py`) for 2.5D depth parallax, atmospheric smoke/haze, film grain, procedural particles (`dust`, `smoke`, `embers`, `snow`, `underwater`), and sweeping `radar` / sonar overlays.
  - Hardware `h264_nvenc` video encoding with automatic `libx264` CPU fallback on non-NVIDIA hosts.
  - Concurrent stage execution (`generate_videos`, `generate_voice`, `generate_music` in parallel) and single-pass FFmpeg assembly (`xfade`, color grading, title cards, sidechain-ducked audio mix, burned-in ASS subtitles).
- **Zero `.env` Files Required**: All defaults work out of the box. Optional cloud API keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `FAL_KEY`, `RUNWAY_API_KEY`, `LUMA_API_KEY`, `REPLICATE_API_TOKEN`, `ELEVENLABS_API_KEY`) are read directly from your OS environment when set.

---

## Repository Structure

```text
.
├── .agents/
│   └── skills/
│       └── create-documentary-video/
│           └── SKILL.md                  # Antigravity single-prompt workflow
├── video_factory/
│   ├── assets/
│   │   └── fonts/                        # Bundled Georgia & Arial documentary fonts
│   ├── engine/
│   │   ├── common.py                     # Paths, logging, retries, validation, thread-safe cache
│   │   ├── gpu_accel.py                  # ModernGL shader renderer & NVENC probe
│   │   ├── storyboard.py                 # Topic -> scenes.json generator & schema normalizer
│   │   ├── generate_images.py            # OpenAI / fal.ai / Replicate / Diffusers / local_cache
│   │   ├── generate_videos.py            # fal.ai / Runway / Luma / Replicate / SVD / GPU local_parallax
│   │   ├── generate_voice.py             # Parallel global Edge TTS / ElevenLabs / OpenAI / SAPI5
│   │   ├── generate_music.py             # Mood-keyed orchestral synthesizer & Foley ambience
│   │   ├── subtitles.py                  # Local Whisper word-timestamp SRT & ASS generator
│   │   ├── assemble_video.py             # Single-pass FFmpeg xfade, grading, audio ducking & render
│   │   └── youtube_metadata.py           # Auto-generated titles, chapters, tags & Shorts kit
│   ├── projects/
│   │   ├── vasily_arkhipov_nuclear_war/  # Example storyboard config
│   │   └── wojtek_the_soldier_bear/      # Example storyboard config
│   ├── create_video.py                   # Main CLI orchestrator
│   ├── requirements.txt
│   └── README.md
├── .gitignore
└── README.md
```

---

## Prerequisites & Installation

- **Python 3.11+**
- **FFmpeg** (automatically resolved from `PATH` or `imageio-ffmpeg`)
- Optional **NVIDIA GPU** with recent drivers for `ModernGL` shader rendering and `h264_nvenc` acceleration (automatically falls back to CPU OpenCV + `libx264` if unavailable)

Install Python dependencies:

```bash
pip install -r video_factory/requirements.txt
```

---

## Quick Start

### 1. Create a Video from Any Topic (CLI)

```bash
python video_factory/create_video.py --topic "The Antikythera Mechanism" --aspect 9:16 --duration 75
```

Or specify a custom project slug, aspect ratio, mood, and scene count:

```bash
python video_factory/create_video.py \
  --topic "Ernest Shackleton's Endurance Expedition" \
  --project shackleton_endurance \
  --aspect 16:9 \
  --duration 85 \
  --mood dramatic \
  --scenes 7
```

> **Note on Reference Images**: When no cloud image API key (`FAL_KEY`, `OPENAI_API_KEY`, `REPLICATE_API_TOKEN`) is exported in your environment, initialize the workspace with `--init-only`, place your `1080×1920` (or `1920×1080`) `scene_01.png` ... `scene_NN.png` stills into `video_factory/projects/<slug>/assets/images/`, and run `python video_factory/create_video.py --project <slug>`.

### 2. Regenerate a Single Scene

Edit `video_factory/projects/<slug>/config/scenes.json`, then regenerate only that scene:

```bash
python video_factory/create_video.py --project vasily_arkhipov_nuclear_war --scene 4 --force
```

### 3. CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--topic` | — | Topic prompt (generates `scenes.json` if missing) |
| `--project` | slug of `--topic` | Project folder under `video_factory/projects/` |
| `--aspect` | `9:16` | Output aspect ratio: `9:16` (`1080×1920`), `16:9` (`1920×1080`), `1:1` (`1080×1080`) |
| `--duration` | `75.0` | Target duration in seconds |
| `--scenes` | `7` | Number of scenes for auto-generated storyboards |
| `--mood` | `emotional_orchestral` | Score palette: `emotional_orchestral`, `inspiring`, `dramatic`, `somber`, `mystery` |
| `--scene` | — | Regenerate a single scene (e.g. `5` or `scene_05`) |
| `--force` | `False` | Ignore asset cache and regenerate |
| `--init-only` | `False` | Create `scenes.json` and project folders without rendering |
| `--no-whisper` | `False` | Use proportional timing instead of local Whisper alignment |
| `--no-subtitles` | `False` | Render final MP4 without burned-in ASS subtitles |

---

## Content-Adaptive Narration & Audio Mixing

Narrator selection in [`video_factory/engine/generate_voice.py`](video_factory/engine/generate_voice.py) adapts dynamically to each video's topic, mood, or optional per-scene `voice` overrides in `scenes.json`:

| `voice.style` / `mood` | Edge Neural Voice | Pacing & Pitch | Best For |
| :--- | :--- | :--- | :--- |
| `warm_storyteller` (`emotional_orchestral`) | `en-US-AndrewMultilingualNeural` | `rate=+0%`, `pitch=-4Hz` | Heartfelt human/animal stories |
| `dramatic_suspense` (`dramatic`) | `en-US-ChristopherNeural` | `rate=-2%`, `pitch=-6Hz` | Crises, war history, tension |
| `british_documentary` (`somber`) | `en-GB-RyanNeural` | `rate=-2%`, `pitch=-4Hz` | Classic solemn historical pieces |
| `inspiring_epic` (`inspiring`) | `en-US-GuyNeural` | `rate=+2%`, `pitch=-2Hz` | Science, exploration, triumphs |
| `mystery_investigative` (`mystery`) | `en-US-SteffanNeural` | `rate=-2%`, `pitch=-5Hz` | Unsolved mysteries, investigations |
| `calm_female` | `en-US-AvaMultilingualNeural` | `rate=+0%`, `pitch=-2Hz` | Empathetic biographical stories |
| `british_female` | `en-GB-SoniaNeural` | `rate=+0%`, `pitch=-2Hz` | Refined cultural/art documentaries |

- **Vocal Mastering Chain**: Silence trimming → `75 Hz` high-pass → warmth (`155 Hz +3.5 dB`) & clarity (`3.2 kHz +1.8 dB`) EQ → `3:1` compression → `-16 LUFS` loudness normalization → automatic tempo fit inside scene windows.
- **Master Audio Mix**: Orchestral score ducked under narration via FFmpeg `sidechaincompress`, layered with scene-matched Foley ambience (`submarine_sonar`, `naval_command`, `battlefield_distant`, `ocean_waves`, `desert_wind`, `city_rain`, etc.) and transition impacts, mastered to `-14 LUFS`.

---

## Optional Cloud AI Backends (OS Environment Variables)

The pipeline runs completely without `.env` files. To switch any stage to a cloud AI provider, export the corresponding environment variable before running:

- **Storyboard LLM**: `OPENAI_API_KEY` or `GEMINI_API_KEY`
- **Images**: `FAL_KEY` (`flux-pro/v1.1`), `OPENAI_API_KEY` (`gpt-image-1`), or `REPLICATE_API_TOKEN`
- **Image-to-Video Animation**: `FAL_KEY` (Kling/Luma/Wan), `RUNWAY_API_KEY`, `LUMA_API_KEY`, or `REPLICATE_API_TOKEN`
- **Narration Override**: `ELEVENLABS_API_KEY` or `OPENAI_API_KEY` (leave unset to keep the consistent global `en-US-AndrewMultilingualNeural` narrator)
- **GPU Toggle**: `USE_GPU=0` to force CPU rendering/encoding
