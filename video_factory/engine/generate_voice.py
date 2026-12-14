"""Generic Stage 3: Generate per-scene documentary narration matched to content & mood."""

from __future__ import annotations

import asyncio
import html
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests

from common import (
    ProjectPaths,
    check_credentials,
    filter_scenes,
    get_ffmpeg_exe,
    has_credential,
    load_cache_manifest,
    load_config,
    prompt_hash,
    retry_call,
    save_cache_manifest,
    setup_logging,
    validate_audio_file,
)

# Content-adaptive voice presets mapped by documentary style or project mood
VOICE_PROFILES: dict[str, dict[str, str]] = {
    "warm_storyteller": {
        "edge_voice": "en-US-AndrewMultilingualNeural",
        "rate": "+0%",
        "pitch": "-4Hz",
        "openai_voice": "onyx",
    },
    "dramatic_suspense": {
        "edge_voice": "en-US-ChristopherNeural",
        "rate": "-2%",
        "pitch": "-6Hz",
        "openai_voice": "onyx",
    },
    "british_documentary": {
        "edge_voice": "en-GB-RyanNeural",
        "rate": "-2%",
        "pitch": "-4Hz",
        "openai_voice": "fable",
    },
    "inspiring_epic": {
        "edge_voice": "en-US-GuyNeural",
        "rate": "+2%",
        "pitch": "-2Hz",
        "openai_voice": "echo",
    },
    "mystery_investigative": {
        "edge_voice": "en-US-SteffanNeural",
        "rate": "-2%",
        "pitch": "-5Hz",
        "openai_voice": "ash",
    },
    "calm_female": {
        "edge_voice": "en-US-AvaMultilingualNeural",
        "rate": "+0%",
        "pitch": "-2Hz",
        "openai_voice": "nova",
    },
    "british_female": {
        "edge_voice": "en-GB-SoniaNeural",
        "rate": "+0%",
        "pitch": "-2Hz",
        "openai_voice": "shimmer",
    },
}

MOOD_TO_VOICE_STYLE: dict[str, str] = {
    "emotional_orchestral": "warm_storyteller",
    "dramatic": "dramatic_suspense",
    "somber": "british_documentary",
    "inspiring": "inspiring_epic",
    "mystery": "mystery_investigative",
}


def resolve_voice_profile(config: dict[str, Any], scene: dict[str, Any] | None = None) -> dict[str, str]:
    """Select voice settings dynamically based on scene override, project.voice, mood, and env."""
    proj = config.get("project", {})
    mood = proj.get("mood", "emotional_orchestral")
    proj_voice = proj.get("voice") if isinstance(proj.get("voice"), dict) else {}
    scene_voice = scene.get("voice") if (scene and isinstance(scene.get("voice"), dict)) else {}

    style_name = (
        scene_voice.get("style")
        or proj_voice.get("style")
        or MOOD_TO_VOICE_STYLE.get(mood, "warm_storyteller")
    )
    base = dict(VOICE_PROFILES.get(style_name, VOICE_PROFILES["warm_storyteller"]))

    for key in ("edge_voice", "rate", "pitch", "openai_voice"):
        if proj_voice.get(key):
            base[key] = str(proj_voice[key])
        if scene_voice.get(key):
            base[key] = str(scene_voice[key])

    if os.getenv("EDGE_TTS_VOICE"):
        base["edge_voice"] = os.environ["EDGE_TTS_VOICE"]
    if os.getenv("EDGE_TTS_RATE"):
        base["rate"] = os.environ["EDGE_TTS_RATE"]
    if os.getenv("EDGE_TTS_PITCH"):
        base["pitch"] = os.environ["EDGE_TTS_PITCH"]
    if os.getenv("OPENAI_TTS_VOICE"):
        base["openai_voice"] = os.environ["OPENAI_TTS_VOICE"]

    base["style"] = style_name
    return base


def _probe_audio_duration(path: Path) -> float:
    try:
        import soundfile as sf

        return float(sf.info(str(path)).duration)
    except Exception:
        from pydub import AudioSegment

        return len(AudioSegment.from_file(str(path))) / 1000.0


def _master_narration_wav(
    src_path: Path,
    dst_wav: Path,
    *,
    deepen_pitch: bool = False,
    max_duration_sec: float | None = None,
) -> None:
    ffmpeg = get_ffmpeg_exe()
    tmp_pre = dst_wav.with_suffix(".pre.wav")
    tmp_wav = dst_wav.with_suffix(".tmp.wav")

    pre_filters = [
        "silenceremove=start_periods=1:start_threshold=-45dB",
        "areverse",
        "silenceremove=start_periods=1:start_threshold=-45dB",
        "areverse",
    ]
    if deepen_pitch:
        pre_filters.extend(["aresample=48000", "asetrate=48000*0.94", "aresample=48000", "atempo=1.06"])
    else:
        pre_filters.append("aresample=48000")

    proc_pre = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(src_path), "-af", ",".join(pre_filters),
            "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(tmp_pre),
        ],
        capture_output=True,
        text=True,
    )
    if proc_pre.returncode != 0:
        raise RuntimeError(f"FFmpeg pre-mastering failed: {proc_pre.stderr[-500:]}")

    filters: list[str] = []
    if max_duration_sec is not None and max_duration_sec > 1.0:
        raw_dur = _probe_audio_duration(tmp_pre)
        if raw_dur > max_duration_sec:
            tempo = min(1.55, max(1.01, (raw_dur + 0.12) / max_duration_sec))
            filters.append(f"atempo={tempo:.4f}")

    filters.extend(
        [
            "highpass=f=75",
            "equalizer=f=155:t=q:w=1.2:g=3.5",
            "equalizer=f=3200:t=q:w=1.5:g=1.8",
            "acompressor=threshold=-18dB:ratio=3:attack=12:release=140:makeup=2",
            "loudnorm=I=-16:TP=-1.5:LRA=8",
            "apad=pad_dur=0.10",
        ]
    )

    proc = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(tmp_pre), "-af", ",".join(filters),
            "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(tmp_wav),
        ],
        capture_output=True,
        text=True,
    )
    tmp_pre.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg vocal mastering failed: {proc.stderr[-500:]}")
    tmp_wav.replace(dst_wav)


def generate_via_elevenlabs(text: str, out_raw: Path) -> None:
    api_key = os.environ["ELEVENLABS_API_KEY"]
    voice_id = os.getenv("ELEVENLABS_VOICE_ID", "pNInz6obpgDQGcFmaJgB")
    resp = requests.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
        json={
            "text": text,
            "model_id": os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2"),
            "voice_settings": {"stability": 0.68, "similarity_boost": 0.82, "style": 0.25, "use_speaker_boost": True},
        },
        headers={"xi-api-key": api_key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
        timeout=90,
    )
    resp.raise_for_status()
    out_raw.write_bytes(resp.content)


def generate_via_openai(text: str, out_raw: Path, profile: dict[str, str]) -> None:
    from openai import OpenAI

    client = OpenAI()
    with client.audio.speech.with_streaming_response.create(
        model="tts-1-hd",
        voice=profile["openai_voice"],
        input=text,
        speed=0.95,
    ) as response:
        response.stream_to_file(str(out_raw))


def generate_via_edge(text: str, out_raw: Path, profile: dict[str, str]) -> None:
    import edge_tts

    async def _save() -> None:
        await edge_tts.Communicate(
            text, voice=profile["edge_voice"], rate=profile["rate"], pitch=profile["pitch"]
        ).save(str(out_raw))

    asyncio.run(_save())


def generate_via_local_sapi(text: str, out_raw: Path) -> None:
    if os.name != "nt":
        raise RuntimeError("local_sapi backend is supported on Windows only.")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    joined = ' <break time="320ms"/> '.join(html.escape(s) for s in sentences)
    ssml = (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">'
        f'<prosody rate="1.05" volume="100">{joined}</prosody></speak>'
    )
    ssml_file = out_raw.with_suffix(".ssml.xml")
    ssml_file.write_text(ssml, encoding="utf-8")
    ps_script = f"""
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$maleVoice = $synth.GetInstalledVoices() | Where-Object {{ $_.VoiceInfo.Gender -eq 'Male' }} | Select-Object -First 1
if ($maleVoice) {{ $synth.SelectVoice($maleVoice.VoiceInfo.Name) }}
$synth.SetOutputToWaveFile('{str(out_raw).replace("'", "''")}')
$ssmlContent = Get-Content -Raw -Encoding UTF8 '{str(ssml_file).replace("'", "''")}'
$synth.SpeakSsml($ssmlContent)
$synth.Dispose()
"""
    try:
        proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"SAPI5 synthesis failed: {proc.stderr}")
    finally:
        ssml_file.unlink(missing_ok=True)


def select_backend(requested: str, logger) -> str:
    if requested != "auto":
        return requested
    if has_credential("ELEVENLABS_API_KEY"):
        return "elevenlabs"
    if has_credential("OPENAI_API_KEY"):
        return "openai"
    try:
        import edge_tts  # noqa: F401

        return "edge"
    except ImportError:
        pass
    logger.info("Using offline Windows SAPI5 voice backend ('local_sapi').")
    return "local_sapi"


def run(
    paths: ProjectPaths,
    *,
    scene_filter: str | None = None,
    backend: str | None = None,
    force: bool = False,
) -> list[Path]:
    logger = setup_logging("generate_voice", paths)
    paths.ensure_dirs()
    config = load_config(paths)
    scenes = filter_scenes(config, scene_filter)

    check_credentials(["ELEVENLABS_API_KEY", "OPENAI_API_KEY"], logger)
    chosen = select_backend(backend or os.getenv("VOICE_BACKEND", "auto"), logger)
    proj_profile = resolve_voice_profile(config)
    logger.info(
        "Voice backend: %s (style=%s, voice=%s, rate=%s, pitch=%s)",
        chosen,
        proj_profile["style"],
        proj_profile["edge_voice"] if chosen == "edge" else proj_profile["openai_voice"],
        proj_profile["rate"],
        proj_profile["pitch"],
    )

    manifest = load_cache_manifest(paths)
    voice_cache = manifest.setdefault("voice", {})

    def _process_scene(scene: dict[str, Any]) -> tuple[str, Path, dict[str, Any] | None]:
        scene_id = scene["id"]
        text = scene["narration"].strip()
        profile = resolve_voice_profile(config, scene)
        out_wav = paths.audio_dir / f"narration_{scene_id}.wav"
        p_hash = prompt_hash(
            f"{text}|{chosen}|{profile['edge_voice']}|{profile['rate']}|{profile['pitch']}|{profile['openai_voice']}"
        )

        cached = voice_cache.get(scene_id, {})
        dur = validate_audio_file(out_wav)
        if not force and dur and cached.get("prompt_hash") == p_hash:
            logger.info("[CACHE HIT] %s (%.2fs)", out_wav.name, dur)
            return scene_id, out_wav, None

        logger.info("Generating narration for %s (%s / %s)...", scene_id, chosen, profile["edge_voice"])
        raw_path = out_wav.with_suffix(".raw.wav" if chosen == "local_sapi" else ".raw.mp3")

        def _invoke() -> None:
            if chosen == "elevenlabs":
                generate_via_elevenlabs(text, raw_path)
            elif chosen == "openai":
                generate_via_openai(text, raw_path, profile)
            elif chosen == "edge":
                generate_via_edge(text, raw_path, profile)
            elif chosen == "local_sapi":
                generate_via_local_sapi(text, raw_path)
            else:
                raise ValueError(f"Unsupported voice backend: {chosen}")

        retry_call(_invoke, logger=logger, operation_name=f"Voice[{scene_id}]")
        max_narr = max(2.5, float(scene["duration_sec"]) - 1.35)
        _master_narration_wav(
            raw_path, out_wav, deepen_pitch=(chosen == "local_sapi"), max_duration_sec=max_narr
        )
        raw_path.unlink(missing_ok=True)

        dur = validate_audio_file(out_wav)
        if not dur:
            raise RuntimeError(f"Narration failed validation: {out_wav}")

        logger.info("Saved & mastered %s (%.2fs)", out_wav.name, dur)
        return scene_id, out_wav, {
            "prompt_hash": p_hash,
            "backend": chosen,
            "style": profile["style"],
            "voice": profile["edge_voice"] if chosen == "edge" else profile["openai_voice"],
            "duration_sec": round(dur, 3),
        }

    workers = 1 if chosen == "local_sapi" else min(4, max(1, len(scenes)))
    outputs: list[Path] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for scene_id, out_wav, cache_entry in pool.map(_process_scene, scenes):
            outputs.append(out_wav)
            if cache_entry:
                voice_cache[scene_id] = cache_entry

    save_cache_manifest(paths, {"voice": voice_cache})
    return outputs
