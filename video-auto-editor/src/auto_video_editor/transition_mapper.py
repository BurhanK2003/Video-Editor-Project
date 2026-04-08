from __future__ import annotations

import bisect
from dataclasses import replace

from .audio_analyzer import energy_at_time
from .models import TimelineClip


def map_transition_from_energy(energy: float) -> tuple[str, float]:
    # Reference shorts grammar: default to hard cuts, reserve stylized transitions for peaks.
    if energy < 0.24:
        return "jump_cut", 0.0
    if energy < 0.52:
        return "jump_cut", 0.0
    if energy < 0.72:
        return "whip", 0.14
    if energy < 0.82:
        return "zoom_blur", 0.16
    if energy < 0.86:
        return "zoom_in", 0.20
    return "zoom_in", 0.18


def _resolve_transition_type(existing: str, energy_based: str, energy: float) -> str:
    current = str(existing or "").strip().lower()
    if current in {"jump_cut", "zoom_in", "zoom_blur", "whip", "smash_cut", "fade"}:
        # Keep low-energy intentional fades from planner/AI.
        if current == "fade" and energy <= 0.62:
            return "fade"
        # Upgrade weak hard cuts when energy says this beat should move harder.
        if current == "jump_cut" and energy >= 0.70:
            return energy_based
        return current
    return energy_based


def _scene_emotion_shift(current_emotion: str, next_emotion: str) -> bool:
    cur = str(current_emotion or "").strip().lower()
    nxt = str(next_emotion or "").strip().lower()
    if not cur or not nxt:
        return False
    return cur != nxt


def _snap_time_to_beat(timestamp: float, beats: list[float], tolerance: float = 0.2) -> float:
    if not beats:
        return timestamp
    idx = bisect.bisect_left(beats, timestamp)
    candidates: list[float] = []
    if idx < len(beats):
        candidates.append(beats[idx])
    if idx > 0:
        candidates.append(beats[idx - 1])
    if not candidates:
        return timestamp
    nearest = min(candidates, key=lambda b: abs(b - timestamp))
    if abs(nearest - timestamp) <= max(0.01, tolerance):
        return float(nearest)
    return timestamp


def apply_energy_and_beat_mapping(
    timeline: list[TimelineClip],
    rms_times: list[float],
    rms_values: list[float],
    beat_times: list[float],
    log: callable | None = None,
) -> list[TimelineClip]:
    if not timeline:
        return []

    cuts = [float(clip.timeline_end) for clip in timeline[:-1]]

    adaptive_tolerance = 0.18
    if len(beat_times) >= 3:
        gaps = [max(1e-4, float(beat_times[i + 1] - beat_times[i])) for i in range(len(beat_times) - 1)]
        avg_gap = sum(gaps) / max(1, len(gaps))
        adaptive_tolerance = max(0.08, min(0.22, avg_gap * 0.35))

    snapped = [_snap_time_to_beat(ts, beat_times, tolerance=adaptive_tolerance) for ts in cuts]

    # Smooth abrupt snap jitter so neighboring cuts keep plausible rhythm spacing.
    for i in range(1, len(snapped)):
        if snapped[i] <= snapped[i - 1] + 0.12:
            snapped[i] = snapped[i - 1] + 0.12

    rebuilt: list[TimelineClip] = []
    cursor = 0.0
    for idx, clip in enumerate(timeline):
        end = float(timeline[-1].timeline_end) if idx == len(timeline) - 1 else float(snapped[idx])
        if end <= cursor + 0.10:
            end = cursor + max(0.10, float(clip.timeline_end - clip.timeline_start))

        cut_energy = energy_at_time(rms_times, rms_values, end)
        energy_transition, transition_seconds = map_transition_from_energy(cut_energy)
        transition_type = _resolve_transition_type(
            existing=str(getattr(clip, "transition_type", "") or ""),
            energy_based=energy_transition,
            energy=cut_energy,
        )

        if idx < len(timeline) - 1:
            next_clip = timeline[idx + 1]
            if _scene_emotion_shift(getattr(clip, "emotion", ""), getattr(next_clip, "emotion", "")):
                if transition_type == "jump_cut" and cut_energy >= 0.58:
                    transition_type = "zoom_blur"
                    transition_seconds = max(0.14, transition_seconds)

        rebuilt.append(
            replace(
                clip,
                timeline_start=cursor,
                timeline_end=end,
                transition_type=transition_type,
                transition_seconds=transition_seconds,
            )
        )
        cursor = end

    if log:
        log(
            "Transition mapping: "
            f"cuts={len(cuts)}, beats={len(beat_times)}, rms_points={len(rms_values)}, tol={adaptive_tolerance:.2f}s"
        )
    return rebuilt
