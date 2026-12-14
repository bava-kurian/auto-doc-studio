"""Generic Stage 4: Generate mood-matched orchestral soundtrack & per-scene ambience/SFX."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import requests
import soundfile as sf
from scipy import signal

from common import (
    ProjectPaths,
    check_credentials,
    has_credential,
    load_cache_manifest,
    load_config,
    prompt_hash,
    retry_call,
    save_cache_manifest,
    setup_logging,
    validate_audio_file,
)

SAMPLE_RATE = 48000

MOOD_PROGRESSIONS: dict[str, list[tuple[int, list[int]]]] = {
    "emotional_orchestral": [
        (50, [50, 57, 62, 65]),  # Dm
        (46, [46, 53, 58, 62]),  # Bb
        (53, [53, 60, 65, 69]),  # F
        (48, [48, 55, 60, 64]),  # C
        (45, [45, 52, 57, 64]),  # A7sus4
    ],
    "inspiring": [
        (48, [48, 55, 60, 64]),  # C
        (43, [43, 50, 55, 59]),  # G
        (45, [45, 52, 57, 60]),  # Am
        (41, [41, 48, 53, 57]),  # F
    ],
    "dramatic": [
        (45, [45, 52, 57, 60]),  # Am
        (41, [41, 48, 53, 57]),  # F
        (43, [43, 50, 55, 59]),  # G
        (40, [40, 47, 52, 56]),  # E
    ],
    "somber": [
        (40, [40, 47, 52, 55]),  # Em
        (48, [48, 55, 60, 64]),  # C
        (45, [45, 52, 57, 60]),  # Am
        (47, [47, 54, 59, 63]),  # B
    ],
    "mystery": [
        (45, [45, 52, 57, 63]),  # Am(b5)/C
        (46, [46, 53, 58, 64]),  # Bbmaj7#11
        (48, [48, 55, 60, 63]),  # Cm
        (43, [43, 50, 55, 62]),  # Gsus4
    ],
}


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _bandlimited_string_voice(freq_hz: float, n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / sr
    vib = 1.0 + 0.0032 * np.sin(2.0 * np.pi * 5.2 * t + rng.uniform(0, 2 * np.pi))
    out = np.zeros(n, dtype=np.float32)
    for det in (-0.0035, 0.0, 0.0038):
        phase_base = 2.0 * np.pi * freq_hz * (1.0 + det) * np.cumsum(vib) / sr
        for k in range(1, 7):
            out += (1.0 / (k**1.35)) * np.sin(k * phase_base + rng.uniform(0, 2 * np.pi))
    out /= 3.2
    b, a = signal.butter(2, min(0.45, 2200.0 / (sr * 0.5)), btype="low")
    return signal.lfilter(b, a, out).astype(np.float32)


def _piano_harp_note(freq_hz: float, dur_sec: float, sr: int) -> np.ndarray:
    n = int(dur_sec * sr)
    t = np.arange(n, dtype=np.float32) / sr
    env = np.exp(-t * 2.1) * np.minimum(1.0, t / 0.015)
    sig = (
        0.65 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t) * np.exp(-t * 3.5)
        + 0.10 * np.sin(2.0 * np.pi * 3.0 * freq_hz * t) * np.exp(-t * 5.0)
    )
    return (sig * env).astype(np.float32)


def _stereo_reverb(stereo: np.ndarray, sr: int, wet: float = 0.28) -> np.ndarray:
    reverb = np.zeros_like(stereo, dtype=np.float32)
    for idx, (d_ms, g) in enumerate(zip((29.7, 37.1, 41.1, 43.7, 67.3, 89.1), (0.58, 0.54, 0.50, 0.46, 0.36, 0.28))):
        d_samp = int(d_ms * sr / 1000.0)
        ch = idx % 2
        if d_samp < len(stereo):
            reverb[d_samp:, ch] += stereo[:-d_samp, ch] * g
            reverb[d_samp:, 1 - ch] += stereo[:-d_samp, ch] * (g * 0.45)
    b, a = signal.butter(1, 3200.0 / (sr * 0.5), btype="low")
    reverb[:, 0] = signal.lfilter(b, a, reverb[:, 0])
    reverb[:, 1] = signal.lfilter(b, a, reverb[:, 1])
    return (stereo * (1.0 - wet) + reverb * wet).astype(np.float32)


def synthesize_orchestral_score(scenes: list[dict[str, Any]], mood: str, out_wav: Path) -> None:
    total_dur = sum(float(s["duration_sec"]) for s in scenes) + 2.0
    total_samples = int(total_dur * SAMPLE_RATE)
    mix = np.zeros((total_samples, 2), dtype=np.float32)
    rng = np.random.default_rng(1942)

    palette = MOOD_PROGRESSIONS.get(mood, MOOD_PROGRESSIONS["emotional_orchestral"])
    cursor_sec = 0.0

    for s_idx, scene in enumerate(scenes):
        s_dur = float(scene["duration_sec"])
        n_chords = 2 if s_dur < 14.0 else 3
        c_dur = s_dur / n_chords
        is_climax = (scene.get("ambience") == "battlefield_distant") or (s_idx == len(scenes) - 3)

        for c_idx in range(n_chords):
            bass_midi, chord_notes = palette[(s_idx * 2 + c_idx) % len(palette)]
            start_s = int((cursor_sec + c_idx * c_dur) * SAMPLE_RATE)
            n_samp = min(total_samples - start_s, int((c_dur + 1.2) * SAMPLE_RATE))
            if n_samp <= 0:
                continue

            pad = np.zeros((n_samp, 2), dtype=np.float32)
            cello = _bandlimited_string_voice(_midi_to_hz(bass_midi - 12), n_samp, SAMPLE_RATE, rng)
            pad[:, 0] += cello * 0.34
            pad[:, 1] += cello * 0.34

            for n_i, midi_note in enumerate(chord_notes):
                pan = 0.25 + 0.5 * (n_i / max(1, len(chord_notes) - 1))
                voice = _bandlimited_string_voice(_midi_to_hz(midi_note), n_samp, SAMPLE_RATE, rng)
                gain = 0.25 if is_climax else 0.20
                pad[:, 0] += voice * gain * (1.0 - pan)
                pad[:, 1] += voice * gain * pan

            att = min(n_samp // 3, int(0.85 * SAMPLE_RATE))
            rel = min(n_samp // 3, int(1.1 * SAMPLE_RATE))
            env = np.ones(n_samp, dtype=np.float32)
            if att > 0:
                env[:att] = np.linspace(0.0, 1.0, att, dtype=np.float32)
            if rel > 0:
                env[-rel:] = np.linspace(1.0, 0.0, rel, dtype=np.float32)
            pad *= env[:, None]

            arp_step = c_dur / len(chord_notes)
            for a_i, midi_note in enumerate(chord_notes):
                offset = int(a_i * arp_step * SAMPLE_RATE)
                note_wave = _piano_harp_note(_midi_to_hz(midi_note + 12), 2.4, SAMPLE_RATE)
                end_pos = min(n_samp, offset + len(note_wave))
                if end_pos > offset:
                    seg = note_wave[: end_pos - offset] * 0.14
                    pad[offset:end_pos, 0] += seg * (0.65 if a_i % 2 == 0 else 0.35)
                    pad[offset:end_pos, 1] += seg * (0.35 if a_i % 2 == 0 else 0.65)

            if is_climax:
                for beat_t in np.arange(0.0, c_dur, 1.5):
                    b_off = int(beat_t * SAMPLE_RATE)
                    t_imp = np.arange(int(0.8 * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
                    drum = np.sin(2.0 * np.pi * (58.0 - 12.0 * t_imp) * t_imp) * np.exp(-t_imp * 5.5) * 0.20
                    end_b = min(n_samp, b_off + len(drum))
                    if end_b > b_off:
                        pad[b_off:end_b, 0] += drum[: end_b - b_off]
                        pad[b_off:end_b, 1] += drum[: end_b - b_off]

            mix[start_s : start_s + n_samp] += pad

        cursor_sec += s_dur

    fade_out = int(3.5 * SAMPLE_RATE)
    if fade_out < len(mix):
        mix[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)[:, None]

    mix = _stereo_reverb(mix, SAMPLE_RATE, wet=0.30)
    mix = mix / (np.max(np.abs(mix)) + 1e-6) * 0.72
    sf.write(str(out_wav), mix, SAMPLE_RATE, subtype="PCM_16")


def synthesize_scene_ambience(scene: dict[str, Any], out_wav: Path) -> None:
    dur = float(scene["duration_sec"]) + 0.5
    n = int(dur * SAMPLE_RATE)
    amb = scene.get("ambience", "gentle_camp")
    rng = np.random.default_rng(700 + int(scene["scene_number"]))
    wl = rng.normal(0.0, 1.0, n).astype(np.float32)
    wr = rng.normal(0.0, 1.0, n).astype(np.float32)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE

    if amb in ("desert_wind", "ocean_waves"):
        hi = 620 if amb == "desert_wind" else 420
        b, a = signal.butter(3, [120 / (SAMPLE_RATE * 0.5), hi / (SAMPLE_RATE * 0.5)], btype="band")
        mod = 0.50 + 0.45 * np.sin(2.0 * np.pi * (0.17 if amb == "desert_wind" else 0.12) * t)
        stereo = np.stack([signal.lfilter(b, a, wl), signal.lfilter(b, a, wr)], axis=-1) * (mod * 0.34)[:, None]
    elif amb == "city_rain":
        b, a = signal.butter(2, [400 / (SAMPLE_RATE * 0.5), 3200 / (SAMPLE_RATE * 0.5)], btype="band")
        stereo = np.stack([signal.lfilter(b, a, wl), signal.lfilter(b, a, wr)], axis=-1) * 0.18
    elif amb == "submarine_sonar":
        # Deep underwater hull rumble + periodic 1180Hz sonar ping + muted metallic hull creaks
        b, a = signal.butter(2, 160 / (SAMPLE_RATE * 0.5), btype="low")
        hull = np.stack([signal.lfilter(b, a, wl), signal.lfilter(b, a, wr)], axis=-1) * 0.34
        stereo = hull.copy()
        for ping_t in np.arange(0.9, dur - 0.8, 2.8):
            idx = int(ping_t * SAMPLE_RATE)
            plen = min(n - idx, int(1.4 * SAMPLE_RATE))
            if plen > 0:
                tp = np.arange(plen, dtype=np.float32) / SAMPLE_RATE
                ping = (
                    np.sin(2.0 * np.pi * 1180.0 * tp) * np.exp(-tp * 3.8) * 0.16
                    + np.sin(2.0 * np.pi * 2360.0 * tp) * np.exp(-tp * 6.0) * 0.04
                )
                stereo[idx : idx + plen, 0] += ping * 0.9
                stereo[idx : idx + plen, 1] += ping * 0.75
        for mech_t in np.arange(1.6, dur - 0.5, 2.3):
            idx = int(mech_t * SAMPLE_RATE)
            mlen = min(n - idx, int(0.14 * SAMPLE_RATE))
            if mlen > 0:
                tm = np.arange(mlen, dtype=np.float32) / SAMPLE_RATE
                click = np.sin(2.0 * np.pi * 135.0 * tm) * np.exp(-tm * 35.0) * 0.12
                stereo[idx : idx + mlen, 0] += click * 0.6
                stereo[idx : idx + mlen, 1] += click * 0.85
    elif amb == "naval_command":
        # Low-frequency ventilation hum + subtle radar sweep tick
        hum = (0.045 * np.sin(2 * np.pi * 55 * t) + 0.025 * np.sin(2 * np.pi * 110 * t)).astype(np.float32)
        b, a = signal.butter(2, 260 / (SAMPLE_RATE * 0.5), btype="low")
        air = np.stack([signal.lfilter(b, a, wl), signal.lfilter(b, a, wr)], axis=-1) * 0.12
        stereo = air + hum[:, None]
        for tick_t in np.arange(0.5, dur - 0.3, 1.5):
            idx = int(tick_t * SAMPLE_RATE)
            tlen = min(n - idx, int(0.08 * SAMPLE_RATE))
            if tlen > 0:
                tt = np.arange(tlen, dtype=np.float32) / SAMPLE_RATE
                beep = np.sin(2.0 * np.pi * 880.0 * tt) * np.exp(-tt * 42.0) * 0.07
                stereo[idx : idx + tlen, 0] += beep
                stereo[idx : idx + tlen, 1] += beep
    elif amb == "laboratory_hum":
        hum = (0.06 * np.sin(2 * np.pi * 60 * t) + 0.03 * np.sin(2 * np.pi * 120 * t)).astype(np.float32)
        b, a = signal.butter(2, 240 / (SAMPLE_RATE * 0.5), btype="low")
        air = np.stack([signal.lfilter(b, a, wl), signal.lfilter(b, a, wr)], axis=-1) * 0.08
        stereo = air + hum[:, None]
    elif amb in ("gentle_camp", "camp_activity", "military_parade"):
        b, a = signal.butter(2, 480 / (SAMPLE_RATE * 0.5), btype="low")
        stereo = np.stack([signal.lfilter(b, a, wl), signal.lfilter(b, a, wr)], axis=-1) * 0.14
        step_int = 0.75 if amb == "military_parade" else 1.15
        for st in np.arange(0.6, dur - 0.5, step_int):
            idx = int(st * SAMPLE_RATE)
            ilen = int(0.12 * SAMPLE_RATE)
            if idx + ilen < n:
                ti = np.arange(ilen, dtype=np.float32) / SAMPLE_RATE
                thud = np.sin(2 * np.pi * 88 * ti) * np.exp(-ti * 32) * 0.14
                stereo[idx : idx + ilen, 0] += thud * 0.5
                stereo[idx : idx + ilen, 1] += thud * 0.5
    elif amb == "battlefield_distant":
        b, a = signal.butter(2, 180 / (SAMPLE_RATE * 0.5), btype="low")
        stereo = np.stack([signal.lfilter(b, a, wl), signal.lfilter(b, a, wr)], axis=-1) * 0.40
        for bt in np.arange(1.8, max(2.0, dur - 1.5), 3.8):
            idx = int(bt * SAMPLE_RATE)
            blen = int(1.3 * SAMPLE_RATE)
            if idx + blen < n:
                tb = np.arange(blen, dtype=np.float32) / SAMPLE_RATE
                boom = np.sin(2 * np.pi * (46 - 14 * tb) * tb) * np.exp(-tb * 2.6) * 0.25
                stereo[idx : idx + blen, 0] += boom * 0.8
                stereo[idx : idx + blen, 1] += boom * 0.65
    else:
        b, a = signal.butter(2, 340 / (SAMPLE_RATE * 0.5), btype="low")
        stereo = np.stack([signal.lfilter(b, a, wl), signal.lfilter(b, a, wr)], axis=-1)
        stereo *= (0.10 + 0.06 * np.sin(2.0 * np.pi * 0.12 * t))[:, None]

    fade = min(n // 4, int(0.4 * SAMPLE_RATE))
    stereo[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    stereo[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    sf.write(str(out_wav), np.clip(stereo, -0.95, 0.95), SAMPLE_RATE, subtype="PCM_16")


def synthesize_transition_impact(out_wav: Path) -> None:
    dur = 1.4
    n = int(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    rng = np.random.default_rng(42)
    sub = np.sin(2 * np.pi * (68.0 - 28.0 * (t / dur)) * t) * np.exp(-t * 2.8) * 0.55
    b, a = signal.butter(2, 350 / (SAMPLE_RATE * 0.5), btype="low")
    whoosh = signal.lfilter(b, a, rng.normal(0, 1, n).astype(np.float32)) * np.exp(-((t - 0.25) ** 2) / 0.08) * 0.35
    mono = (sub + whoosh).astype(np.float32)
    sf.write(str(out_wav), np.clip(np.stack([mono, mono], axis=-1), -0.95, 0.95), SAMPLE_RATE, subtype="PCM_16")


def generate_music_via_elevenlabs(prompt: str, dur_sec: float, out_path: Path) -> None:
    resp = requests.post(
        "https://api.elevenlabs.io/v1/sound-generation",
        json={"text": prompt, "duration_seconds": min(22.0, dur_sec), "prompt_influence": 0.45},
        headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"], "Content-Type": "application/json"},
        timeout=120,
    )
    resp.raise_for_status()
    out_path.write_bytes(resp.content)


def generate_music_via_replicate(prompt: str, dur_sec: float, out_path: Path) -> None:
    import replicate

    output = replicate.run(
        "meta/musicgen:671ac645ce5e552cc63a54a2bbff63fcf798043055d2dac5fc9e36a837eedcfb",
        input={"prompt": prompt, "duration": int(min(30, round(dur_sec))), "model_version": "stereo-melody-large"},
    )
    r = requests.get(str(output), timeout=120)
    r.raise_for_status()
    out_path.write_bytes(r.content)


def select_backend(requested: str, logger) -> str:
    if requested != "auto":
        return requested
    if has_credential("ELEVENLABS_API_KEY"):
        return "elevenlabs"
    if has_credential("REPLICATE_API_TOKEN"):
        return "replicate"
    logger.info("Using local procedural orchestral + Foley synthesizer ('procedural_orchestral').")
    return "procedural_orchestral"


def run(paths: ProjectPaths, *, backend: str | None = None, force: bool = False) -> dict[str, Any]:
    logger = setup_logging("generate_music", paths)
    paths.ensure_dirs()
    config = load_config(paths)
    proj = config["project"]
    scenes = config["scenes"]
    mood = proj.get("mood", "emotional_orchestral")

    check_credentials(["ELEVENLABS_API_KEY", "REPLICATE_API_TOKEN"], logger)
    chosen = select_backend(backend or os.getenv("MUSIC_BACKEND", "auto"), logger)
    logger.info("Music backend: %s (mood=%s)", chosen, mood)

    manifest = load_cache_manifest(paths)
    audio_cache = manifest.setdefault("music", {})
    music_wav = paths.audio_dir / "soundtrack_orchestral.wav"
    total_dur = sum(float(s["duration_sec"]) for s in scenes)
    score_prompt = f"{mood.replace('_', ' ')} cinematic documentary orchestral score for {proj.get('topic', proj['title'])}"
    score_hash = prompt_hash(f"{score_prompt}|{total_dur}|{chosen}|{len(scenes)}")

    if not force and validate_audio_file(music_wav) and audio_cache.get("score_hash") == score_hash:
        logger.info("[CACHE HIT] %s", music_wav.name)
    else:
        if chosen == "procedural_orchestral":
            synthesize_orchestral_score(scenes, mood, music_wav)
        elif chosen == "elevenlabs":
            raw = music_wav.with_suffix(".raw.mp3")
            retry_call(lambda: generate_music_via_elevenlabs(score_prompt, 22.0, raw), logger=logger, operation_name="Music[ElevenLabs]")
            from pydub import AudioSegment

            seg = AudioSegment.from_file(str(raw))
            looped = seg
            while len(looped) < int((total_dur + 2) * 1000):
                looped = looped.append(seg, crossfade=1200)
            looped[: int((total_dur + 2) * 1000)].fade_out(3000).export(str(music_wav), format="wav")
            raw.unlink(missing_ok=True)
        elif chosen == "replicate":
            raw = music_wav.with_suffix(".raw.wav")
            retry_call(lambda: generate_music_via_replicate(score_prompt, 30.0, raw), logger=logger, operation_name="Music[Replicate]")
            from pydub import AudioSegment

            seg = AudioSegment.from_file(str(raw))
            looped = seg
            while len(looped) < int((total_dur + 2) * 1000):
                looped = looped.append(seg, crossfade=1200)
            looped[: int((total_dur + 2) * 1000)].fade_out(3000).export(str(music_wav), format="wav")
            raw.unlink(missing_ok=True)
        else:
            raise ValueError(f"Unsupported music backend: {chosen}")
        audio_cache["score_hash"] = score_hash
        save_cache_manifest(paths, manifest)
        logger.info("Saved %s", music_wav.name)

    ambience_paths: list[Path] = []
    for scene in scenes:
        amb_path = paths.audio_dir / f"ambience_{scene['id']}.wav"
        amb_hash = prompt_hash(f"{scene['id']}|{scene.get('ambience')}|{scene['duration_sec']}")
        if not force and validate_audio_file(amb_path) and audio_cache.get(scene["id"]) == amb_hash:
            logger.info("[CACHE HIT] %s", amb_path.name)
        else:
            synthesize_scene_ambience(scene, amb_path)
            audio_cache[scene["id"]] = amb_hash
            save_cache_manifest(paths, manifest)
        ambience_paths.append(amb_path)

    impact_wav = paths.audio_dir / "transition_impact.wav"
    if force or not validate_audio_file(impact_wav):
        synthesize_transition_impact(impact_wav)

    return {"music": music_wav, "ambience": ambience_paths, "impact": impact_wav}
