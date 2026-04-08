from __future__ import annotations

import os
import shutil
import importlib
from pathlib import Path


def _common_windows_binary_candidates(name: str) -> list[str]:
    exe = f"{name}.exe"
    home = Path.home()
    candidates = [
        Path("C:/ffmpeg/bin") / exe,
        Path("C:/Program Files/ffmpeg/bin") / exe,
        Path("C:/Program Files (x86)/ffmpeg/bin") / exe,
        Path("C:/ProgramData/chocolatey/bin") / exe,
        home / "scoop" / "shims" / exe,
        home / "AppData/Local/Microsoft/WinGet/Packages" / exe,
    ]
    return [str(p) for p in candidates if p.exists()]


def _resolve_binary(name: str, env_keys: list[str]) -> str | None:
    for key in env_keys:
        raw = str(os.getenv(key, "")).strip().strip('"')
        if raw and Path(raw).exists():
            return raw

    hit = shutil.which(name)
    if hit:
        return hit

    for candidate in _common_windows_binary_candidates(name):
        if Path(candidate).exists():
            return candidate
    return None


def ensure_pillow_compatibility() -> None:
    """Backfill Pillow constants removed in newer releases but still used by MoviePy."""
    try:
        from PIL import Image
    except Exception:
        return

    if hasattr(Image, "ANTIALIAS"):
        return

    resampling = getattr(Image, "Resampling", None)
    if resampling is not None and hasattr(resampling, "LANCZOS"):
        Image.ANTIALIAS = resampling.LANCZOS


def ensure_ffmpeg_for_moviepy() -> str | None:
    """Resolve an ffmpeg binary path for MoviePy if PATH does not contain ffmpeg."""
    existing = _resolve_binary("ffmpeg", ["FFMPEG_BINARY", "IMAGEIO_FFMPEG_EXE"])
    if existing:
        os.environ["FFMPEG_BINARY"] = existing
        os.environ["IMAGEIO_FFMPEG_EXE"] = existing
        return existing

    try:
        module = importlib.import_module("imageio_ffmpeg")
        resolved = module.get_ffmpeg_exe()
    except Exception:
        return None

    if resolved:
        os.environ["FFMPEG_BINARY"] = resolved
        os.environ["IMAGEIO_FFMPEG_EXE"] = resolved
    return resolved


def ensure_ffmpeg_for_pydub() -> tuple[str | None, str | None]:
    """Resolve ffmpeg/ffprobe paths for pydub decoding and probing."""
    ffmpeg_bin = ensure_ffmpeg_for_moviepy() or _resolve_binary("ffmpeg", ["FFMPEG_BINARY", "IMAGEIO_FFMPEG_EXE"])

    ffprobe_bin = _resolve_binary("ffprobe", ["FFPROBE_BINARY"])
    if not ffprobe_bin and ffmpeg_bin:
        ffmpeg_path = Path(ffmpeg_bin)
        candidate = ffmpeg_path.with_name("ffprobe.exe" if ffmpeg_path.suffix.lower() == ".exe" else "ffprobe")
        if candidate.exists():
            ffprobe_bin = str(candidate)

    if ffmpeg_bin:
        os.environ["FFMPEG_BINARY"] = ffmpeg_bin
        os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg_bin
    if ffprobe_bin:
        os.environ["FFPROBE_BINARY"] = ffprobe_bin

    return ffmpeg_bin, ffprobe_bin
