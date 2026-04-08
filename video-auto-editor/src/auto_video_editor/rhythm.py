from __future__ import annotations

import bisect
import hashlib
import json
import math
import random
import re
import statistics
import struct
import wave
from pathlib import Path

from .models import PlannedSegment, TimelineClip

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
BEAT_SNAP_TOLERANCE_SECONDS = 0.15
MIN_CLIP_DURATION_SECONDS = 0.35
MAX_SHOT_DURATION_SECONDS = 1.78
MUSIC_HISTORY_FILE = ".music_selection_history.json"

CALM_TOKENS = {
    "calm", "soft", "ambient", "drone", "meditative", "nature", "air", "dream", "float", "slow",
}
ENERGY_TOKENS = {
    "fast", "epic", "action", "chase", "intense", "pulse", "driving", "impact", "drums", "rise",
}
SUSPENSE_TOKENS = {
    "dark", "mystery", "suspense", "tense", "thriller", "cinematic", "build", "low", "shadow", "dread",
}

WORD_ACCENT_HINTS = {
    "first", "second", "third", "fourth", "fifth",
    "never", "always", "only", "must", "warning",
    "secret", "new", "hidden", "unknown",
    "biggest", "smallest", "fastest", "slowest",
    "best", "worst", "most", "least", "every", "last",
    "amazing", "incredible", "shocking", "surprising", "impossible",
}


def _safe_scalar(value: object, fallback: float = 0.0) -> float:
    try:
        import numpy as np

        arr = np.asarray(value)
        if arr.ndim == 0:
            return float(arr)
        if arr.size == 0:
            return float(fallback)
        return float(arr.reshape(-1)[0])
    except Exception:
        try:
            return float(value)  # type: ignore[arg-type]
        except Exception:
            return float(fallback)


def _audio_duration_seconds(path: Path) -> float | None:
    try:
        try:
            from moviepy.editor import AudioFileClip
        except Exception:
            from moviepy import AudioFileClip
    except Exception:
        return None

    clip = None
    try:
        clip = AudioFileClip(str(path))
        return float(clip.duration or 0.0)
    except Exception:
        return None
    finally:
        if clip is not None:
            clip.close()


def _music_keyword_score(path: Path) -> float:
    name = path.stem.lower()
    prefer = (
        "ambient", "cinematic", "instrumental", "background", "underscore",
        "soft", "calm", "nature", "documentary", "atmos", "drone",
    )
    avoid = (
        "vocal", "vocals", "song", "lyrics", "trap", "metal", "hard", "bassboost",
        "dubstep", "edm", "phonk", "aggressive", "scream", "shout",
    )
    score = 0.0
    for token in prefer:
        if token in name:
            score += 0.14
    for token in avoid:
        if token in name:
            score -= 0.18
    return score


def _tone_weights_from_text(transcript_text: str) -> dict[str, float]:
    tokens = re.findall(r"[a-zA-Z']+", (transcript_text or "").lower())
    if not tokens:
        return {"calm": 0.34, "energy": 0.33, "suspense": 0.33}

    calm_hits = sum(1 for t in tokens if t in CALM_TOKENS)
    energy_hits = sum(1 for t in tokens if t in ENERGY_TOKENS)
    suspense_hits = sum(1 for t in tokens if t in SUSPENSE_TOKENS)
    total = calm_hits + energy_hits + suspense_hits
    if total <= 0:
        return {"calm": 0.34, "energy": 0.33, "suspense": 0.33}

    # Slight smoothing avoids extreme mode collapse on short transcripts.
    return {
        "calm": (calm_hits + 1.0) / (total + 3.0),
        "energy": (energy_hits + 1.0) / (total + 3.0),
        "suspense": (suspense_hits + 1.0) / (total + 3.0),
    }


def _tone_score_for_track(path: Path, tone_weights: dict[str, float]) -> float:
    name_tokens = set(re.findall(r"[a-zA-Z']+", path.stem.lower()))
    calm = len(name_tokens.intersection(CALM_TOKENS))
    energy = len(name_tokens.intersection(ENERGY_TOKENS))
    suspense = len(name_tokens.intersection(SUSPENSE_TOKENS))
    return (
        tone_weights.get("calm", 0.0) * calm * 0.18
        + tone_weights.get("energy", 0.0) * energy * 0.20
        + tone_weights.get("suspense", 0.0) * suspense * 0.19
    )


def _history_path_for_music_dir(music_path: Path) -> Path:
    return music_path / MUSIC_HISTORY_FILE if music_path.is_dir() else music_path.parent / MUSIC_HISTORY_FILE


def _read_recent_music_history(history_path: Path, max_items: int = 24) -> list[str]:
    try:
        if not history_path.exists():
            return []
        payload = json.loads(history_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return []
        items = payload.get("recent")
        if not isinstance(items, list):
            return []
        return [str(v) for v in items[:max_items]]
    except Exception:
        return []


def _write_recent_music_history(history_path: Path, recent: list[str], max_items: int = 24) -> None:
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"recent": recent[:max_items]}
        history_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    except Exception:
        return


def resolve_music_track(
    music_path: Path | None,
    voiceover_path: Path | None = None,
    transcript_text: str = "",
    log: callable | None = None,
) -> Path | None:
    if music_path is None or not music_path.exists():
        return None
    if music_path.is_file() and music_path.suffix.lower() in AUDIO_EXTENSIONS:
        if log:
            log(f"Music source: using explicit file ({music_path.name})")
        return music_path
    if not music_path.is_dir():
        return None

    tracks = [
        path
        for path in sorted(music_path.rglob("*"))
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    ]
    if not tracks:
        return None

    target_duration = _audio_duration_seconds(voiceover_path) if voiceover_path else None
    tone_weights = _tone_weights_from_text(transcript_text)
    history_path = _history_path_for_music_dir(music_path)
    recent_history = _read_recent_music_history(history_path)
    recent_set = set(recent_history[:4])

    if target_duration is None or target_duration <= 0.0:
        # Even without duration info, avoid selecting the same first sorted file repeatedly.
        ranked = sorted(tracks, key=lambda p: (_music_keyword_score(p) + _tone_score_for_track(p, tone_weights)), reverse=True)
        shortlist = ranked[: max(1, min(5, len(ranked)))]
        filtered = [p for p in shortlist if str(p.resolve()) not in recent_set] or shortlist
        seed_key = f"{voiceover_path or ''}|{len(tracks)}|{transcript_text[:120]}"
        seed = int(hashlib.sha1(seed_key.encode("utf-8")).hexdigest()[:8], 16)
        chosen = random.Random(seed).choice(filtered)
        new_recent = [str(chosen.resolve()), *recent_history]
        _write_recent_music_history(history_path, new_recent)
        if log:
            log(f"Music source: folder mode tone-aware fallback -> {chosen.name}")
        return chosen

    scored: list[tuple[float, Path, float | None]] = []
    for track in tracks:
        dur = _audio_duration_seconds(track)
        duration_score = 0.0
        if dur is not None and dur > 0.0:
            distance = abs(dur - target_duration) / max(12.0, target_duration)
            duration_score = max(-0.7, 0.45 - distance)
            if dur < max(6.0, 0.45 * target_duration):
                duration_score -= 0.30
        tone_score = _tone_score_for_track(track, tone_weights)
        recency_penalty = -0.28 if str(track.resolve()) in recent_set else 0.0
        score = duration_score + _music_keyword_score(track) + tone_score + recency_penalty
        scored.append((score, track, dur))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_k = max(1, min(6, len(scored)))
    top = scored[:top_k]
    # Weighted random among top tracks avoids selecting the same file every run while still preferring best matches.
    min_top = min(item[0] for item in top)
    weights = [max(0.05, (item[0] - min_top) + 0.08) for item in top]
    seed_key = f"{voiceover_path}|{target_duration:.2f}|{transcript_text[:180]}|{len(top)}"
    seed = int(hashlib.sha1(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)
    best_score, best_track, best_dur = rng.choices(top, weights=weights, k=1)[0]
    new_recent = [str(best_track.resolve()), *recent_history]
    _write_recent_music_history(history_path, new_recent)

    if log:
        dur_text = f"{best_dur:.1f}s" if best_dur is not None else "unknown"
        tone_text = (
            f"calm={tone_weights.get('calm', 0.0):.2f}, "
            f"energy={tone_weights.get('energy', 0.0):.2f}, "
            f"suspense={tone_weights.get('suspense', 0.0):.2f}"
        )
        log(
            f"Music source: folder mode best-match -> {best_track.name} "
            f"(score={best_score:.2f}, track={dur_text}, voiceover={target_duration:.1f}s, tone={tone_text}, top-k={top_k})"
        )
    return best_track


def detect_music_beats(music_path: Path, log: callable | None = None) -> list[float]:
    try:
        import librosa
    except Exception:
        if log:
            log("Beat sync fallback: librosa not installed, skipping music beat analysis.")
        return []

    try:
        signal, sample_rate = librosa.load(str(music_path), sr=None, mono=True)
        tempo, beat_frames = librosa.beat.beat_track(y=signal, sr=sample_rate)
        beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate).tolist()
    except Exception as exc:
        if log:
            log(f"Beat sync fallback: music analysis failed ({exc}).")
        return []

    beats = sorted(float(t) for t in beat_times if float(t) > 0.0)
    if log:
        tempo_value = _safe_scalar(tempo, fallback=0.0)
        log(f"Beat sync source: music ({music_path.name}) | beats={len(beats)} | tempo={tempo_value:.1f} BPM")
    return beats


def detect_voiceover_pauses(voiceover_path: Path, log: callable | None = None) -> list[float]:
    if voiceover_path is None or not voiceover_path.exists() or not voiceover_path.is_file():
        if log:
            log(f"Beat sync fallback: voiceover path missing for pause detection ({voiceover_path}).")
        return []

    def _wav_pause_fallback() -> list[float]:
        pauses = _detect_voiceover_pauses_wav_stdlib(voiceover_path)
        if log:
            log(f"Beat sync source: voiceover pauses (wav stdlib fallback) | pauses={len(pauses)}")
        return pauses

    try:
        from pydub import AudioSegment, silence
    except Exception:
        if voiceover_path.suffix.lower() == ".wav":
            return _wav_pause_fallback()
        if log:
            log("Beat sync fallback: pydub not available for pause detection.")
        return []

    # Ensure pydub has explicit encoder/prober paths (important on Windows when PATH is incomplete).
    ffprobe_bin: str | None = None
    try:
        from .ffmpeg_setup import ensure_ffmpeg_for_pydub

        ffmpeg_bin, ffprobe_bin = ensure_ffmpeg_for_pydub()
        if ffmpeg_bin:
            AudioSegment.converter = ffmpeg_bin
            if hasattr(AudioSegment, "ffmpeg"):
                AudioSegment.ffmpeg = ffmpeg_bin
        if ffprobe_bin:
            AudioSegment.ffprobe = ffprobe_bin
    except Exception:
        pass

    ext = voiceover_path.suffix.lower().lstrip(".")
    format_map = {
        "m4a": "mp4",
        "aac": "aac",
        "mp3": "mp3",
        "wav": "wav",
        "flac": "flac",
        "ogg": "ogg",
        "oga": "ogg",
        "opus": "opus",
        "webm": "webm",
    }
    preferred_format = format_map.get(ext)

    try:
        if preferred_format:
            audio = AudioSegment.from_file(str(voiceover_path), format=preferred_format)
        else:
            audio = AudioSegment.from_file(str(voiceover_path))
    except Exception as exc:
        if preferred_format:
            try:
                audio = AudioSegment.from_file(str(voiceover_path))
                exc = None
            except Exception as exc2:
                exc = exc2
        if exc is None:
            silence_threshold = audio.dBFS - 18 if audio.dBFS != float("-inf") else -42
            silence_ranges = silence.detect_silence(
                audio,
                min_silence_len=220,
                silence_thresh=silence_threshold,
                seek_step=10,
            )
            pause_points = [((start_ms + end_ms) / 2000.0) for start_ms, end_ms in silence_ranges if (end_ms - start_ms) >= 220]
            pauses = sorted(float(t) for t in pause_points if float(t) > 0.0)
            if log:
                log(f"Beat sync source: voiceover pauses | pauses={len(pauses)}")
            return pauses

        # Some Windows setups have ffmpeg but no ffprobe; retry with explicit format to reduce probe dependence.
        ext_format = preferred_format or ext
        if "WinError 2" in str(exc) and ext_format:
            try:
                audio = AudioSegment.from_file(str(voiceover_path), format=ext_format)
            except Exception:
                audio = None
            if audio is not None:
                silence_threshold = audio.dBFS - 18 if audio.dBFS != float("-inf") else -42
                silence_ranges = silence.detect_silence(
                    audio,
                    min_silence_len=220,
                    silence_thresh=silence_threshold,
                    seek_step=10,
                )
                pause_points = [
                    ((start_ms + end_ms) / 2000.0)
                    for start_ms, end_ms in silence_ranges
                    if (end_ms - start_ms) >= 220
                ]
                pauses = sorted(float(t) for t in pause_points if float(t) > 0.0)
                if log:
                    log(
                        "Beat sync source: voiceover pauses | "
                        f"pauses={len(pauses)} (decoded with extension fallback; ffprobe={bool(ffprobe_bin)})"
                    )
                return pauses

        if voiceover_path.suffix.lower() == ".wav":
            return _wav_pause_fallback()
        if log:
            msg = f"Beat sync fallback: could not decode voiceover for pause detection ({exc})."
            if "WinError 2" in str(exc):
                msg += " This often means ffmpeg/ffprobe is unavailable to pydub."
            log(msg)
        return []

    silence_threshold = audio.dBFS - 18 if audio.dBFS != float("-inf") else -42
    silence_ranges = silence.detect_silence(
        audio,
        min_silence_len=220,
        silence_thresh=silence_threshold,
        seek_step=10,
    )
    pause_points = [((start_ms + end_ms) / 2000.0) for start_ms, end_ms in silence_ranges if (end_ms - start_ms) >= 220]
    pauses = sorted(float(t) for t in pause_points if float(t) > 0.0)
    if log:
        log(f"Beat sync source: voiceover pauses | pauses={len(pauses)}")
    return pauses


def _pause_points_from_subtitle_gaps(
    subtitle_plan: list[PlannedSegment],
    min_gap_seconds: float = 0.24,
) -> list[float]:
    if not subtitle_plan:
        return []

    words: list[tuple[float, float]] = []
    for seg in subtitle_plan:
        for token in (seg.word_tokens or []):
            try:
                start = float(token.start)
                end = float(token.end)
            except Exception:
                continue
            if end <= start:
                continue
            words.append((start, end))

    if len(words) < 2:
        return []

    words.sort(key=lambda pair: pair[0])
    pauses: list[float] = []
    prev_end = words[0][1]
    for start, end in words[1:]:
        gap = start - prev_end
        if gap >= max(0.12, float(min_gap_seconds)):
            pauses.append(prev_end + gap * 0.5)
        prev_end = max(prev_end, end)
    return sorted(float(t) for t in pauses if float(t) > 0.0)


def _long_pause_points_from_subtitle_gaps(
    subtitle_plan: list[PlannedSegment],
    min_gap_seconds: float = 0.52,
) -> list[float]:
    if not subtitle_plan:
        return []

    ordered = sorted(subtitle_plan, key=lambda seg: float(seg.start))
    long_pauses: list[float] = []
    prev_end = float(ordered[0].end)
    for seg in ordered[1:]:
        start = float(seg.start)
        gap = start - prev_end
        if gap >= max(0.35, float(min_gap_seconds)):
            long_pauses.append(prev_end + gap * 0.5)
        prev_end = max(prev_end, float(seg.end))

    return sorted(float(t) for t in long_pauses if float(t) > 0.0)


def _split_timeline_at_points(
    timeline: list[TimelineClip],
    split_points: list[float],
    *,
    min_clip_duration_seconds: float = MIN_CLIP_DURATION_SECONDS,
    tolerance_seconds: float = 0.12,
    log: callable | None = None,
) -> list[TimelineClip]:
    if not timeline or not split_points:
        return timeline

    points = sorted(float(p) for p in split_points if float(p) > 0.0)
    if not points:
        return timeline

    rebuilt: list[TimelineClip] = []
    split_count = 0
    min_dur = max(0.20, float(min_clip_duration_seconds))
    tol = max(0.03, float(tolerance_seconds))

    for clip in timeline:
        c_start = float(clip.timeline_start)
        c_end = float(clip.timeline_end)
        if c_end <= c_start:
            continue

        inside = [p for p in points if (c_start + min_dur) < p < (c_end - min_dur)]
        if not inside:
            rebuilt.append(clip)
            continue

        boundaries = [c_start]
        for p in inside:
            if abs(p - boundaries[-1]) <= tol:
                continue
            boundaries.append(p)
        boundaries.append(c_end)

        if len(boundaries) <= 2:
            rebuilt.append(clip)
            continue

        src_start = clip.source_start
        src_end = clip.source_end
        src_window = (
            src_start is not None and src_end is not None and float(src_end) > float(src_start)
        )
        clip_dur = c_end - c_start

        for i in range(len(boundaries) - 1):
            seg_start = boundaries[i]
            seg_end = boundaries[i + 1]
            if seg_end - seg_start < min_dur:
                continue

            seg_src_start = None
            seg_src_end = None
            if src_window:
                ratio_a = (seg_start - c_start) / clip_dur
                ratio_b = (seg_end - c_start) / clip_dur
                total_src = float(src_end) - float(src_start)
                seg_src_start = float(src_start) + total_src * ratio_a
                seg_src_end = float(src_start) + total_src * ratio_b

            rebuilt.append(
                TimelineClip(
                    source_path=clip.source_path,
                    timeline_start=seg_start,
                    timeline_end=seg_end,
                    source_start=seg_src_start,
                    source_end=seg_src_end,
                    transition_after=True if i < len(boundaries) - 2 else clip.transition_after,
                    transition_seconds=max(0.10, float(clip.transition_seconds or 0.10)),
                    transition_type=clip.transition_type,
                    emotion=clip.emotion,
                    plan_idx=clip.plan_idx,
                )
            )
            split_count += 1 if i < len(boundaries) - 2 else 0

    if log and split_count > 0:
        log(f"Rhythm sync: inserted {split_count} sentence-boundary cut(s) at long pauses")
    return rebuilt if rebuilt else timeline


def _detect_voiceover_pauses_wav_stdlib(
    voiceover_path: Path,
    min_silence_len_ms: int = 220,
    seek_step_ms: int = 10,
) -> list[float]:
    """Detect pause midpoints from WAV using Python stdlib only (no ffmpeg dependency)."""
    try:
        with wave.open(str(voiceover_path), "rb") as wf:
            channels = int(wf.getnchannels() or 1)
            sample_width = int(wf.getsampwidth() or 0)
            sample_rate = int(wf.getframerate() or 0)
            total_frames = int(wf.getnframes() or 0)

            if sample_rate <= 0 or total_frames <= 0 or sample_width not in {1, 2, 4}:
                return []

            step_frames = max(1, int(sample_rate * max(1, seek_step_ms) / 1000))
            silence_steps_needed = max(1, int(math.ceil(max(40, min_silence_len_ms) / max(1, seek_step_ms))))

            if sample_width == 1:
                peak = 127.0
                fmt_char = "B"
            elif sample_width == 2:
                peak = 32767.0
                fmt_char = "h"
            else:
                peak = 2147483647.0
                fmt_char = "i"

            envelope: list[float] = []
            while True:
                raw = wf.readframes(step_frames)
                if not raw:
                    break

                sample_count = len(raw) // sample_width
                if sample_count <= 0:
                    envelope.append(0.0)
                    continue

                fmt = "<" + (fmt_char * sample_count)
                try:
                    unpacked = struct.unpack(fmt, raw)
                except Exception:
                    envelope.append(0.0)
                    continue

                if sample_width == 1:
                    values = [abs(int(v) - 128) for v in unpacked]
                else:
                    values = [abs(int(v)) for v in unpacked]

                if channels > 1:
                    frames = len(values) // channels
                    if frames <= 0:
                        envelope.append(0.0)
                        continue
                    acc = 0.0
                    pos = 0
                    for _ in range(frames):
                        ch_vals = values[pos : pos + channels]
                        pos += channels
                        acc += float(sum(ch_vals)) / max(1, len(ch_vals))
                    mean_abs = acc / frames
                else:
                    mean_abs = float(sum(values)) / max(1, len(values))

                envelope.append(max(0.0, min(1.0, mean_abs / peak)))

    except Exception:
        return []

    if not envelope:
        return []

    median_env = statistics.median(envelope)
    quiet_env = sorted(envelope)[max(0, int(len(envelope) * 0.15) - 1)] if len(envelope) >= 6 else median_env
    silence_threshold = max(0.004, min(0.045, quiet_env + (median_env - quiet_env) * 0.35))

    pauses: list[float] = []
    run_start: int | None = None
    for idx, amp in enumerate(envelope):
        if amp <= silence_threshold:
            if run_start is None:
                run_start = idx
            continue

        if run_start is not None:
            run_len = idx - run_start
            if run_len >= silence_steps_needed:
                mid_step = run_start + (run_len / 2.0)
                pauses.append(float(mid_step * seek_step_ms / 1000.0))
            run_start = None

    if run_start is not None:
        run_len = len(envelope) - run_start
        if run_len >= silence_steps_needed:
            mid_step = run_start + (run_len / 2.0)
            pauses.append(float(mid_step * seek_step_ms / 1000.0))

    return sorted(float(t) for t in pauses if float(t) > 0.0)


def _extract_emphasis_word_points(subtitle_plan: list[PlannedSegment]) -> list[float]:
    points: list[float] = []
    for seg in subtitle_plan:
        emphasis_words = {
            re.sub(r"[^a-zA-Z0-9']+", "", str(w or "")).lower()
            for w in (seg.emphasis_words or [])
            if str(w or "").strip()
        }
        tokens = [w for w in (seg.word_tokens or []) if (w.text or "").strip()]
        if not tokens:
            continue

        # Detect fast listed words (e.g., relaxed, calm, happy) for flash-style cuts.
        list_like = sum(1 for w in tokens if str(w.text or "").strip().endswith(",")) >= 2 and len(tokens) <= 8

        for token in tokens:
            raw = str(token.text or "").strip()
            normalized = re.sub(r"[^a-zA-Z0-9']+", "", raw).lower()
            if not normalized:
                continue
            is_emphasis = normalized in emphasis_words
            if list_like and normalized not in {"and", "or"}:
                is_emphasis = True
            if normalized in WORD_ACCENT_HINTS:
                is_emphasis = True
            if any(ch.isdigit() for ch in raw):
                is_emphasis = True
            if raw.endswith(("!", "?", ":")):
                is_emphasis = True
            if not is_emphasis:
                continue
            start = float(token.start)
            end = max(start, float(token.end))
            # Use token center to better align cut timing with spoken stress window.
            points.append((start + end) * 0.5)

        # Add a weak clause-end accent point for transition timing when words are long.
        if len(tokens) >= 6:
            points.append(float(tokens[-1].end))

    return sorted(float(p) for p in points if p > 0.0)


def _merge_rhythm_points(*groups: list[float], min_gap: float = 0.07) -> list[float]:
    merged = sorted(float(p) for group in groups for p in group if float(p) > 0.0)
    if not merged:
        return []
    deduped = [merged[0]]
    for point in merged[1:]:
        if point - deduped[-1] >= min_gap:
            deduped.append(point)
    return deduped


def _nearest_point(points: list[float], target: float) -> float | None:
    if not points:
        return None
    idx = bisect.bisect_left(points, target)
    candidates: list[float] = []
    if idx < len(points):
        candidates.append(points[idx])
    if idx > 0:
        candidates.append(points[idx - 1])
    if not candidates:
        return None
    return min(candidates, key=lambda item: abs(item - target))


def snap_timeline_to_rhythm(
    timeline: list[TimelineClip],
    rhythm_points: list[float],
    tolerance_seconds: float = BEAT_SNAP_TOLERANCE_SECONDS,
    min_clip_duration_seconds: float = MIN_CLIP_DURATION_SECONDS,
    log: callable | None = None,
) -> list[TimelineClip]:
    if len(timeline) < 2 or not rhythm_points:
        return timeline

    total_duration = float(timeline[-1].timeline_end)
    boundaries = [float(clip.timeline_end) for clip in timeline[:-1]]
    snapped = list(boundaries)
    snap_count = 0

    for idx, boundary in enumerate(boundaries):
        nearest = _nearest_point(rhythm_points, boundary)
        if nearest is None or abs(nearest - boundary) > tolerance_seconds:
            continue

        prev_boundary = 0.0 if idx == 0 else snapped[idx - 1]
        next_boundary = total_duration if idx == len(boundaries) - 1 else snapped[idx + 1]
        if nearest <= prev_boundary + min_clip_duration_seconds:
            continue
        if nearest >= next_boundary - min_clip_duration_seconds:
            continue

        snapped[idx] = float(nearest)
        snap_count += 1

    if snap_count == 0:
        if log:
            log("Beat sync: no cut points were close enough to snap.")
        return timeline

    rebuilt: list[TimelineClip] = []
    cursor = 0.0
    for idx, clip in enumerate(timeline):
        end = total_duration if idx == len(timeline) - 1 else snapped[idx]
        rebuilt.append(
            TimelineClip(
                source_path=clip.source_path,
                timeline_start=cursor,
                timeline_end=end,
                source_start=clip.source_start,
                source_end=clip.source_end,
                transition_after=clip.transition_after,
                transition_seconds=clip.transition_seconds,
                transition_type=clip.transition_type,
                emotion=clip.emotion,
                plan_idx=clip.plan_idx,
            )
        )
        cursor = end

    if log:
        log(f"Beat sync: snapped {snap_count} cut points within ±{tolerance_seconds:.2f}s")
    return rebuilt


def _enforce_max_shot_duration(
    timeline: list[TimelineClip],
    *,
    max_duration_seconds: float = MAX_SHOT_DURATION_SECONDS,
    min_chunk_seconds: float = MIN_CLIP_DURATION_SECONDS,
    log: callable | None = None,
) -> list[TimelineClip]:
    if not timeline:
        return timeline

    limit = max(float(min_chunk_seconds) + 0.02, float(max_duration_seconds))
    if all((float(c.timeline_end) - float(c.timeline_start)) <= limit for c in timeline):
        return timeline

    rebuilt: list[TimelineClip] = []
    split_count = 0
    cursor = 0.0

    for clip in timeline:
        shot_duration = max(0.0, float(clip.timeline_end) - float(clip.timeline_start))
        if shot_duration <= 0.0:
            continue

        if shot_duration <= limit:
            rebuilt.append(
                TimelineClip(
                    source_path=clip.source_path,
                    timeline_start=cursor,
                    timeline_end=cursor + shot_duration,
                    source_start=clip.source_start,
                    source_end=clip.source_end,
                    transition_after=clip.transition_after,
                    transition_seconds=clip.transition_seconds,
                    transition_type=clip.transition_type,
                    emotion=clip.emotion,
                    plan_idx=clip.plan_idx,
                )
            )
            cursor += shot_duration
            continue

        chunks = max(2, int(math.ceil(shot_duration / limit)))
        while chunks > 1 and (shot_duration / chunks) < min_chunk_seconds:
            chunks -= 1

        chunk_dur = shot_duration / chunks
        split_count += chunks - 1

        src_start = clip.source_start
        src_end = clip.source_end
        src_has_window = (
            src_start is not None
            and src_end is not None
            and float(src_end) > float(src_start)
        )
        src_total = (float(src_end) - float(src_start)) if src_has_window else None

        for idx in range(chunks):
            seg_start = cursor
            seg_end = cursor + chunk_dur
            cursor = seg_end

            seg_src_start = None
            seg_src_end = None
            if src_has_window and src_total is not None:
                ratio_a = idx / chunks
                ratio_b = (idx + 1) / chunks
                seg_src_start = float(src_start) + src_total * ratio_a
                seg_src_end = float(src_start) + src_total * ratio_b

            rebuilt.append(
                TimelineClip(
                    source_path=clip.source_path,
                    timeline_start=seg_start,
                    timeline_end=seg_end,
                    source_start=seg_src_start,
                    source_end=seg_src_end,
                    transition_after=clip.transition_after,
                    transition_seconds=clip.transition_seconds,
                    transition_type=clip.transition_type,
                    emotion=clip.emotion,
                    plan_idx=clip.plan_idx,
                )
            )

    if log and split_count > 0:
        log(f"Rhythm sync: split {split_count} overlong shots to enforce <= {limit:.2f}s")
    return rebuilt


def _force_transitions_at_pauses(
    timeline: list[TimelineClip],
    pause_points: list[float],
    *,
    tolerance_seconds: float = 0.20,
    log: callable | None = None,
) -> list[TimelineClip]:
    if not timeline or not pause_points:
        return timeline

    cut_times = [float(clip.timeline_end) for clip in timeline[:-1]]
    if not cut_times:
        return timeline

    touched_indices: set[int] = set()
    for pause in pause_points:
        idx = bisect.bisect_left(cut_times, float(pause))
        candidates: list[int] = []
        if idx < len(cut_times):
            candidates.append(idx)
        if idx > 0:
            candidates.append(idx - 1)
        if not candidates:
            continue
        nearest_idx = min(candidates, key=lambda i: abs(cut_times[i] - float(pause)))
        if abs(cut_times[nearest_idx] - float(pause)) <= max(0.04, float(tolerance_seconds)):
            touched_indices.add(nearest_idx)

    if not touched_indices:
        return timeline

    rebuilt: list[TimelineClip] = []
    for i, clip in enumerate(timeline):
        if i in touched_indices:
            rebuilt.append(
                TimelineClip(
                    source_path=clip.source_path,
                    timeline_start=clip.timeline_start,
                    timeline_end=clip.timeline_end,
                    source_start=clip.source_start,
                    source_end=clip.source_end,
                    transition_after=True,
                    transition_seconds=max(0.10, float(clip.transition_seconds or 0.10)),
                    transition_type=(clip.transition_type or "jump_cut"),
                    emotion=clip.emotion,
                    plan_idx=clip.plan_idx,
                )
            )
        else:
            rebuilt.append(clip)

    if log:
        log(f"Rhythm sync: enforced transitions at {len(touched_indices)} pause-aligned cuts")
    return rebuilt


def apply_rhythm_sync(
    timeline: list[TimelineClip],
    voiceover_path: Path,
    music_path: Path | None,
    subtitle_plan: list[PlannedSegment] | None = None,
    log: callable | None = None,
) -> list[TimelineClip]:
    beat_points: list[float] = []
    pause_points: list[float] = []
    long_pause_points: list[float] = []
    emphasis_points: list[float] = []
    if music_path is not None:
        beat_points = detect_music_beats(music_path, log=log)

    pause_points = detect_voiceover_pauses(voiceover_path, log=log)
    if not pause_points and subtitle_plan:
        pause_points = _pause_points_from_subtitle_gaps(subtitle_plan)
        if log and pause_points:
            log(f"Beat sync source: subtitle gap fallback | pauses={len(pause_points)}")
    if subtitle_plan:
        long_pause_points = _long_pause_points_from_subtitle_gaps(subtitle_plan)
        emphasis_points = _extract_emphasis_word_points(subtitle_plan)
        # Keep emphasis from over-fragmenting the edit; pause/beat points are primary.
        if len(emphasis_points) > 10:
            emphasis_points = emphasis_points[:10]

    rhythm_points = _merge_rhythm_points(beat_points, pause_points, emphasis_points)
    if not rhythm_points and beat_points:
        rhythm_points = beat_points
    if not rhythm_points:
        rhythm_points = pause_points

    if log:
        log(
            "Rhythm sync points: "
            f"beats={len(beat_points)}, pauses={len(pause_points)}, emphasis={len(emphasis_points)}, total={len(rhythm_points)}"
        )

    synced = snap_timeline_to_rhythm(timeline, rhythm_points=rhythm_points, log=log)
    if long_pause_points:
        synced = _split_timeline_at_points(synced, long_pause_points, log=log)
    synced = _enforce_max_shot_duration(synced, log=log)
    return _force_transitions_at_pauses(synced, pause_points, log=log)