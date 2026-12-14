"""Generic Stage 5: Synchronized subtitle generation using local Whisper + SRT/ASS export."""

from __future__ import annotations

import datetime as dt
import os
import re
from pathlib import Path
from typing import Any

import srt

from common import (
    ProjectPaths,
    ensure_ffmpeg_on_path,
    load_config,
    setup_logging,
    validate_audio_file,
)


def compute_scene_timeline(config: dict[str, Any]) -> list[dict[str, Any]]:
    trans = float(config["project"].get("transition_duration", 0.6))
    scenes = config["scenes"]
    timeline: list[dict[str, Any]] = []
    cursor = 0.0

    for idx, scene in enumerate(scenes):
        dur = float(scene["duration_sec"])
        start = cursor if idx == 0 else max(0.0, cursor - trans)
        end = start + dur
        timeline.append(
            {
                "id": scene["id"],
                "scene_number": int(scene["scene_number"]),
                "title": scene["title"],
                "timeline_start": round(start, 3),
                "timeline_end": round(end, 3),
                "duration_sec": dur,
                "narration_delay": 0.45,
                "narration": scene["narration"].strip(),
            }
        )
        cursor = end
    return timeline


def _split_caption_chunks(text: str, max_words: int = 7) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    chunks: list[str] = []
    for sent in sentences:
        words = sent.split()
        if len(words) <= max_words:
            chunks.append(sent)
            continue
        clauses = [c.strip() for c in re.split(r"(?<=,)\s+", sent) if c.strip()]
        if all(len(c.split()) <= max_words + 1 for c in clauses) and len(clauses) > 1:
            chunks.extend(clauses)
        else:
            for i in range(0, len(words), max_words):
                chunks.append(" ".join(words[i : i + max_words]))
    return chunks


def _whisper_word_spans(wav_path: Path, model: Any) -> list[tuple[str, float, float]]:
    result = model.transcribe(str(wav_path), language="en", word_timestamps=True, fp16=False)
    spans: list[tuple[str, float, float]] = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []):
            tok = w.get("word", "").strip()
            if tok:
                spans.append((tok, float(w["start"]), float(w["end"])))
    return spans


def _align_chunks_to_audio(
    text: str,
    audio_dur: float,
    max_allowed_dur: float,
    word_spans: list[tuple[str, float, float]] | None,
    max_words_per_cue: int = 7,
) -> list[tuple[str, float, float]]:
    chunks = _split_caption_chunks(text, max_words=max_words_per_cue)
    total_words = sum(len(c.split()) for c in chunks)
    usable_dur = min(audio_dur, max_allowed_dur)

    if word_spans and len(word_spans) >= max(2, total_words // 2):
        speech_start = max(0.0, word_spans[0][1])
        speech_end = min(usable_dur, word_spans[-1][2])
        if speech_end - speech_start >= 0.8:
            aligned: list[tuple[str, float, float]] = []
            word_cursor = 0
            n_spans = len(word_spans)
            for idx, chunk in enumerate(chunks):
                c_words = max(1, len(chunk.split()))
                s_t = speech_start if idx == 0 else aligned[-1][2] + 0.04
                word_cursor += c_words
                ratio = min(1.0, word_cursor / max(1, total_words))
                span_idx = min(n_spans - 1, max(0, int(round(ratio * (n_spans - 1)))))
                e_t = word_spans[span_idx][2] if idx < len(chunks) - 1 else speech_end
                e_t = max(s_t + 0.45, min(usable_dur, e_t))
                aligned.append((chunk, s_t, e_t))
            return aligned

    aligned_fb: list[tuple[str, float, float]] = []
    cur = 0.05
    span = max(0.8, usable_dur - 0.15)
    for chunk in chunks:
        frac = len(chunk.split()) / max(1, total_words)
        dur = max(0.55, span * frac)
        end = min(usable_dur, cur + dur)
        aligned_fb.append((chunk, cur, end))
        cur = end + 0.04
    return aligned_fb


def _format_ass_time(sec: float) -> str:
    cs = int(round(max(0.0, sec) * 100))
    return f"{cs // 360000}:{(cs % 360000) // 6000:02d}:{(cs % 6000) // 100:02d}.{cs % 100:02d}"


def write_ass_file(
    items: list[srt.Subtitle], ass_path: Path, title: str, width: int, height: int, aspect: str
) -> None:
    if aspect == "16:9":
        fontsize, margin_lr, margin_v = 48, 140, 85
    elif aspect == "1:1":
        fontsize, margin_lr, margin_v = 44, 90, 120
    else:
        fontsize, margin_lr, margin_v = 44, 90, 260

    header = f"""[Script Info]
Title: {title}
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,{fontsize},&H00FFFFFF,&H000000FF,&H40000000,&H80000000,-1,0,0,0,100,100,0.5,0,1,2.5,2.2,2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for item in items:
        s = _format_ass_time(item.start.total_seconds())
        e = _format_ass_time(item.end.total_seconds())
        lines.append(f"Dialogue: 0,{s},{e},Default,,0,0,0,,{item.content.replace(chr(10), r'\\N')}")
    ass_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(paths: ProjectPaths, *, use_whisper: bool = True) -> tuple[Path, Path]:
    logger = setup_logging("subtitles", paths)
    paths.ensure_dirs()
    ensure_ffmpeg_on_path(paths)
    config = load_config(paths)
    proj = config["project"]
    width, height = int(proj["width"]), int(proj["height"])
    aspect = proj.get("aspect_ratio", "9:16")
    timeline = compute_scene_timeline(config)
    max_words = 10 if aspect == "16:9" else 7

    whisper_model = None
    if use_whisper:
        try:
            import whisper

            model_name = os.getenv("WHISPER_MODEL", "base")
            logger.info("Loading Whisper model '%s'...", model_name)
            whisper_model = whisper.load_model(model_name, device="cpu")
        except Exception as exc:
            logger.warning("Whisper unavailable (%s); using proportional audio timing.", exc)

    sub_items: list[srt.Subtitle] = []
    idx_counter = 1

    for idx_e, entry in enumerate(timeline):
        wav_path = paths.audio_dir / f"narration_{entry['id']}.wav"
        dur = validate_audio_file(wav_path) or (entry["duration_sec"] - 1.0)
        word_spans = None
        if whisper_model is not None and wav_path.exists():
            try:
                word_spans = _whisper_word_spans(wav_path, whisper_model)
            except Exception as exc:
                logger.warning("Whisper failed on %s: %s", wav_path.name, exc)

        base_t = entry["timeline_start"] + entry["narration_delay"]
        if idx_e + 1 < len(timeline):
            next_base = timeline[idx_e + 1]["timeline_start"] + timeline[idx_e + 1]["narration_delay"]
            max_window = max(1.0, min(entry["duration_sec"] - entry["narration_delay"], next_base - base_t - 0.12))
        else:
            max_window = max(1.0, entry["duration_sec"] - entry["narration_delay"] - 0.3)

        chunks = _align_chunks_to_audio(
            entry["narration"], dur, max_window, word_spans, max_words_per_cue=max_words
        )
        for text, rel_s, rel_e in chunks:
            sub_items.append(
                srt.Subtitle(
                    index=idx_counter,
                    start=dt.timedelta(seconds=base_t + rel_s),
                    end=dt.timedelta(seconds=base_t + rel_e),
                    content=text,
                )
            )
            idx_counter += 1

    srt_path = paths.output_dir / f"{paths.slug}_subtitles.srt"
    srt_path.write_text(srt.compose(sub_items), encoding="utf-8")

    ass_path = paths.output_dir / f"{paths.slug}_subtitles.ass"
    write_ass_file(sub_items, ass_path, proj.get("title", paths.slug), width, height, aspect)

    logger.info("Generated %d subtitle cues -> %s", len(sub_items), srt_path.name)
    return srt_path, ass_path
