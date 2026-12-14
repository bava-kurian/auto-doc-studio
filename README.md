<div align="center">

# 🎬 CineForge AI — Documentary Video Factory

**Turn a single topic or prompt into a fully narrated, scored, subtitled, color-graded documentary (`9:16`, `16:9`, or `1:1`) — GPU-accelerated and orchestrated end-to-end in Python.**

<p>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img alt="GPU Accelerated" src="https://img.shields.io/badge/GPU-ModernGL%20%2B%20NVENC-76B900?style=for-the-badge&logo=nvidia&logoColor=white" />
  <img alt="FFmpeg" src="https://img.shields.io/badge/FFmpeg-Single--Pass%20Render-007808?style=for-the-badge&logo=ffmpeg&logoColor=white" />
  <img alt="Whisper Subtitles" src="https://img.shields.io/badge/Whisper-Word--Synced%20SRT-412991?style=for-the-badge&logo=openai&logoColor=white" />
  <img alt="Zero Env Files" src="https://img.shields.io/badge/Config-Zero%20.env%20Required-F59E0B?style=for-the-badge" />
</p>

[Quick Start](#-quick-start) • [Architecture](#-pipeline-architecture) • [GPU Performance](#-gpu-performance-benchmark) • [Voice & Sound](#-adaptive-narration--sound-design) • [CLI Reference](#-cli-reference)

</div>

---

## ✨ Why CineForge AI?

Most AI video scripts stop at stitching static images together. **CineForge AI** is a complete, multi-project documentary production engine designed to run **locally out of the box** (zero paid API keys required) while seamlessly upgrading to cloud AI backends whenever environment keys are exported.

| Capability | What It Does |
| :--- | :--- |
| 🚀 **GPU Shader + NVENC Engine** | Single-pass `ModernGL` OpenGL fragment shader renders 2.5D depth parallax, atmospheric haze, 35mm grain, bokeh particles (`dust`, `smoke`, `embers`, `snow`, `underwater`), and sweeping `radar` overlays directly into `h264_nvenc`. |
| 🎙️ **Content-Adaptive Narration** | Dynamically matches Edge Neural TTS voice, rate, and pitch to each story's tone (`dramatic_suspense`, `warm_storyteller`, `british_documentary`, `inspiring_epic`, `mystery_investigative`, `calm_female`, `british_female`), mastered to `-16 LUFS`. |
| 🎻 **Procedural Orchestral & Foley** | Generates mood-matched multi-layer string/cello/piano scores alongside scene-specific Foley (`submarine_sonar`, `naval_command`, `battlefield_distant`, `ocean_waves`, `desert_wind`, `city_rain`) with sidechain ducking. |
| 📝 **Whisper Subtitle Alignment** | Aligns ground-truth narration to word-level `openai-whisper` timestamps, exporting clean `.srt` and vertical-safe `.ass` tracks with burned-in styling. |
| 📺 **Auto YouTube Upload Kit** | Computes exact crossfade-adjusted chapter timestamps and generates `youtube_metadata.md` & `.json` with title options, description, hashtags, tags, and Studio checklist. |
| 🧠 **Single-Prompt Agent Skill** | Includes [`.agents/skills/create-documentary-video/SKILL.md`](.agents/skills/create-documentary-video/SKILL.md) so AI coding agents can produce a finished documentary from a single natural-language prompt. |

---

## 🏗 Pipeline Architecture

```mermaid
flowchart LR
    T["Topic / Prompt or scenes.json"] --> SB["storyboard.py<br/>Schema & Consistency Anchors"]
    SB --> IMG["generate_images.py<br/>9:16 / 16:9 / 1:1 Stills"]
    IMG --> PAR

    subgraph PAR["Concurrent Stage Execution"]
        direction TB
        VID["generate_videos.py<br/>ModernGL GPU Shader + NVENC / Cloud I2V"]
        VOX["generate_voice.py<br/>Parallel Adaptive TTS + -16 LUFS Master"]
        MUS["generate_music.py<br/>Mood Score + Foley Ambience + SFX"]
    end

    VOX --> SUB["subtitles.py<br/>Whisper Word Alignment -> SRT / ASS"]
    VID --> ASM["assemble_video.py<br/>FFmpeg xfade + Grade + Ducking + Overlays"]
    VOX --> ASM
    MUS --> ASM
    SUB --> ASM

    ASM --> OUT["<slug>_final.mp4 + youtube_metadata.md"]
```

---

## ⚡ GPU Performance Benchmark

Measured on an **80.4s `1080×1920 @ 30fps`** documentary (*Vasily Arkhipov – October 1962*, 7 scenes / 13 segments) on **NVIDIA GeForce RTX 3050 6GB Laptop GPU**:

| Stage | CPU Sequential Baseline | GPU + Parallel Pipeline | Speedup |
| :--- | :---: | :---: | :---: |
| Video + Voice + Music Generation (`--force`) | `12m 25s` | **`1m 11s`** | **~10.5× faster** |
| Edge Neural TTS (7 scenes) | `~1m 50s` | **`5s`** | **~22× faster** |
| Final Assembly (`xfade` + grade + audio + ASS) | `~2m 05s` | **`~1m 00s`** | **~2.1× faster** |
| **Total End-to-End (from scratch)** | **`14m 50s`** | **`~2m 23s`** | **~6.2× faster** |

> On hosts without an NVIDIA GPU, `gpu_accel.py` automatically falls back to OpenCV CPU rendering and `libx264` encoding (`USE_GPU=0` also forces CPU mode).

---

## 🚀 Quick Start

### 1. Install Prerequisites

- **Python 3.11+**
- **FFmpeg** (resolved automatically from `PATH` or `imageio-ffmpeg`)

```bash
pip install -r video_factory/requirements.txt
```

### 2. Generate a Video from Any Topic

```bash
python video_factory/create_video.py \
  --topic "Ernest Shackleton's Endurance Expedition" \
  --project shackleton_endurance \
  --aspect 16:9 \
  --duration 80 \
  --mood dramatic
```

<details>
<summary><b>Using local reference images without cloud image API keys</b></summary>

1. Scaffold the workspace and storyboard first:
   ```bash
   python video_factory/create_video.py --topic "Your Topic" --project your_slug --init-only
   ```
2. Place `scene_01.png` ... `scene_NN.png` in `video_factory/projects/your_slug/assets/images/`.
3. Run the full GPU render:
   ```bash
   python video_factory/create_video.py --project your_slug
   ```

</details>

### 3. Regenerate a Single Scene

Edit `video_factory/projects/<slug>/config/scenes.json`, then rebuild only that scene without touching cached clips:

```bash
python video_factory/create_video.py --project vasily_arkhipov_nuclear_war --scene 4 --force
```

---

## 🎙 Adaptive Narration & Sound Design

Narration automatically adapts to each project's `mood` or explicit `project.voice` / per-scene `voice` configuration in [`video_factory/engine/generate_voice.py`](video_factory/engine/generate_voice.py):

| Style / Mood | Edge Neural Voice | Rate & Pitch | Best Suited For |
| :--- | :--- | :---: | :--- |
| `warm_storyteller` (`emotional_orchestral`) | `en-US-AndrewMultilingualNeural` | `+0%` / `-4Hz` | Heartfelt human & animal history |
| `dramatic_suspense` (`dramatic`) | `en-US-ChristopherNeural` | `-2%` / `-6Hz` | Cold War crises, war history, tension |
| `british_documentary` (`somber`) | `en-GB-RyanNeural` | `-2%` / `-4Hz` | Classic solemn historical narratives |
| `inspiring_epic` (`inspiring`) | `en-US-GuyNeural` | `+2%` / `-2Hz` | Exploration, science, breakthroughs |
| `mystery_investigative` (`mystery`) | `en-US-SteffanNeural` | `-2%` / `-5Hz` | Enigmas & historical investigations |
| `calm_female` | `en-US-AvaMultilingualNeural` | `+0%` / `-2Hz` | Biographical & human-interest stories |
| `british_female` | `en-GB-SoniaNeural` | `+0%` / `-2Hz` | Art, culture & archival profiles |

- **Vocal Mastering**: Silence trim → `75 Hz` high-pass → warmth (`155 Hz +3.5 dB`) & clarity (`3.2 kHz +1.8 dB`) EQ → `3:1` compression → `-16 LUFS` loudness normalization → automatic tempo fit inside scene windows.
- **Audio Mix**: Orchestral score ducked beneath narration via FFmpeg `sidechaincompress`, layered with scene Foley (`submarine_sonar`, `naval_command`, `battlefield_distant`, `ocean_waves`, `desert_wind`, `city_rain`, `laboratory_hum`) and transition impacts, mastered to `-14 LUFS`.

---

## 🛠 CLI Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--topic` | — | Topic prompt (auto-generates `scenes.json` if missing) |
| `--project` | slug of `--topic` | Project workspace under `video_factory/projects/` |
| `--aspect` | `9:16` | `9:16` (`1080×1920`), `16:9` (`1920×1080`), or `1:1` (`1080×1080`) |
| `--duration` | `75.0` | Target duration in seconds |
| `--scenes` | `7` | Number of scenes for auto-generated storyboards |
| `--mood` | `emotional_orchestral` | `emotional_orchestral`, `inspiring`, `dramatic`, `somber`, `mystery` |
| `--scene` | — | Regenerate a single scene (e.g. `5` or `scene_05`) |
| `--force` | `False` | Ignore asset cache and regenerate |
| `--init-only` | `False` | Create `scenes.json` and directories without rendering |
| `--no-whisper` | `False` | Skip Whisper and use proportional caption timing |
| `--no-subtitles` | `False` | Export final MP4 without burned-in ASS subtitles |

---

## ☁ Optional Cloud AI Providers (No `.env` Required)

Export any of these OS environment variables to switch stages from local/free defaults to cloud AI providers:

| Provider / Stage | Environment Variable |
| :--- | :--- |
| Storyboard LLM | `OPENAI_API_KEY` or `GEMINI_API_KEY` |
| Reference Image Generation | `FAL_KEY` (`flux-pro/v1.1`), `OPENAI_API_KEY` (`gpt-image-1`), or `REPLICATE_API_TOKEN` |
| Neural Image-to-Video (I2V) | `FAL_KEY` (Kling/Luma/Wan), `RUNWAY_API_KEY`, `LUMA_API_KEY`, or `REPLICATE_API_TOKEN` |
| Studio TTS Override | `ELEVENLABS_API_KEY` or `OPENAI_API_KEY` |
| Force CPU Rendering | `USE_GPU=0` |

---

## 📂 Project Layout

```text
.
├── .agents/skills/create-documentary-video/
│   └── SKILL.md                          # Single-prompt Antigravity agent skill
├── video_factory/
│   ├── assets/fonts/                     # Bundled Georgia & Arial documentary fonts
│   ├── engine/                           # Modular GPU, voice, music, subtitle & assembly engine
│   ├── projects/
│   │   ├── vasily_arkhipov_nuclear_war/  # Example: Cold War 9:16 suspense documentary
│   │   └── wojtek_the_soldier_bear/      # Example: WWII 9:16 historical documentary
│   ├── create_video.py                   # Main CLI orchestrator
│   ├── requirements.txt
│   └── README.md
├── .gitignore
└── README.md
```
