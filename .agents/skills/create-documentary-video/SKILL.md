---
name: create-documentary-video
description: >-
  Generate a complete, cinematic documentary or short-form video from a single
  user prompt using the reusable video_factory pipeline in this workspace.
  Activate whenever the user asks to create, generate, or make a video or
  documentary on any topic (e.g., "Make a video about ...", "Create a
  documentary on ...").
---

# Create Documentary Video (Single-Prompt Workflow)

Use `d:\AI videos\video_factory\` to produce a complete narrated, scored,
subtitled MP4 and YouTube upload kit from a single user prompt.

## Procedure

1. **Parse Request & Choose Slug**
   - Pick a clean `slug` (lowercase letters/numbers/underscores, e.g. `cher_ami_wwi_pigeon`).
   - Extract user preferences if mentioned, otherwise default to:
     - `aspect_ratio`: `"9:16"` (`1080x1920`, or `"16:9"` `1920x1080` if requested)
     - `duration`: `70–85` seconds (`7` scenes of `7–18s`, split into `5–9.5s` `video_segments`)
     - `mood`: `"emotional_orchestral"` (`inspiring`, `dramatic`, `somber`, or `mystery`)
     - `fps`: `30`

2. **Initialize Project & Write Custom Storyboard**
   - Create `d:\AI videos\video_factory\projects\<slug>\config\scenes.json` directly with rich, factually accurate documentary storytelling:
     - `project.voice`: match the narrator voice style to the content (`warm_storyteller` for heartfelt/human-interest stories, `dramatic_suspense` for Cold War/crisis thrillers, `british_documentary` for solemn classic history, `inspiring_epic` for exploration/science, `mystery_investigative` for enigmas, `calm_female` or `british_female` when a female narrator fits best), or specify explicit `edge_voice`, `rate`, `pitch`.
     - `consistency`: detailed `subject_anchor`, `environment_anchor`, `style_anchor`, and `negative_prompt` (no cartoons, no embedded text/watermarks, no extra limbs).
     - `youtube`: `hook_summary`, `hashtags`, `tags`, `pinned_comment`.
     - `scenes` (7 scenes):
       - Each `narration` must fit comfortably in `duration_sec - 1.5` seconds (~2.2–2.5 words/sec).
       - Keep `on_screen_text` minimal (title card on Scene 1 and Scene 7; key dates/labels on 1–2 pivotal scenes).
       - Match `ambience` (`desert_wind`, `gentle_camp`, `camp_activity`, `military_parade`, `battlefield_distant`, `warm_evening`, `sunset_finale`, `ocean_waves`, `city_rain`, `forest_breeze`, `laboratory_hum`) and `particles` (`dust`, `smoke`, `embers`, `snow`, `none`).
       - Split any scene longer than `10s` into two `video_segments` of `5–9.5s` each.

3. **Generate Consistent Reference Images**
   - Check whether `FAL_KEY`, `OPENAI_API_KEY`, or `REPLICATE_API_TOKEN` is set in the OS environment.
   - If no cloud image API key is set, invoke `image-generator` subagent(s) to generate photorealistic, text-free stills matching `aspect_ratio` for every scene, then convert/normalize them into:
     `d:\AI videos\video_factory\projects\<slug>\assets\images\scene_01.png` ... `scene_NN.png`
     (using `PIL.ImageOps.fit(..., (width, height), Image.Resampling.LANCZOS)`).
   - Visually spot-check key stills via `read_file` to ensure consistency and zero text/watermarks.

4. **Run the Automated Production Pipeline**
   - Execute:
     ```powershell
     python "d:\AI videos\video_factory\create_video.py" --project "<slug>"
     ```
   - This automatically runs:
     - `generate_images` (validates/normalizes cached images or uses cloud API)
     - `generate_videos` (uses `FAL_KEY`/`RUNWAY_API_KEY`/`LUMA_API_KEY`/`REPLICATE_API_TOKEN` or CUDA SVD if available; otherwise falls back to `local_parallax` — always clearly inform the user when `local_parallax` was used)
     - `generate_voice` (uses `elevenlabs`/`openai` if keyed, otherwise free neural `edge` TTS `en-US-AndrewMultilingualNeural` with automatic duration fitting & broadcast mastering)
     - `generate_music` (orchestral score matched to `mood` + per-scene Foley ambience + transition impacts)
     - `subtitles` (local Whisper word-timestamp alignment -> `<slug>_subtitles.srt` & `.ass`)
     - `assemble_video` (MoviePy prep + FFmpeg `xfade`, color grading, title overlays, sidechain-ducked audio mix, burned-in ASS subtitles -> `<slug>_final.mp4`)
     - `youtube_metadata` (`output/youtube_metadata.md` & `.json`)

5. **Verify Outputs Before Replying**
   - Read `<slug>_subtitles.srt` to verify zero overlapping cues.
   - Extract 2–3 frames from `<slug>_final.mp4` using `ffmpeg` into scratch and inspect with `read_file` to confirm title cards, safe areas, and subtitles look clean.
   - Report the final MP4, subtitles, and `youtube_metadata.md` with clickable `file://` links.
