from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import threading
import time
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import quote, unquote

from .models import PlannedSegment, TimelineClip


def _repo_root() -> Path:
    # .../video-auto-editor/src/auto_video_editor/remotion_renderer.py -> .../video-auto-editor
    return Path(__file__).resolve().parents[2]


def _find_npm() -> str | None:
    """Find npm executable, handling Windows .cmd wrapper."""
    # Try direct npm first (Linux/Mac)
    npm_bin = shutil.which("npm")
    if npm_bin:
        return npm_bin
    
    # Try npm.cmd (Windows)
    if platform.system() == "Windows":
        npm_cmd = shutil.which("npm.cmd")
        if npm_cmd:
            return npm_cmd
    
    return None


def _find_remotion_cli(project_dir: Path) -> str | None:
    """Resolve local Remotion CLI binary from node_modules/.bin."""
    bin_dir = project_dir / "node_modules" / ".bin"
    candidates = ["remotion.cmd", "remotion", "remotion.ps1"] if platform.system() == "Windows" else ["remotion"]
    for name in candidates:
        candidate = bin_dir / name
        if candidate.exists():
            return str(candidate)
    return None


def _to_posix_path(path: Path | str | None) -> str:
    if path is None:
        return ""
    return str(Path(path).resolve()).replace("\\", "/")


def _find_free_port() -> int:
    """Find an available port on localhost."""
    sock = socket.socket()
    sock.bind(('', 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _start_filesystem_server() -> tuple[HTTPServer, int]:
    """
    Start a local HTTP server serving the filesystem root.
    This allows Remotion to access any local file via HTTP instead of file://.
    Returns (server, port) tuple.
    """
    port = _find_free_port()
    
    class RootHTTPRequestHandler(SimpleHTTPRequestHandler):
        """HTTP handler that serves filesystem root with CORS headers."""
        def translate_path(self, path):
            path = unquote(path)
            # Map HTTP paths directly to filesystem paths
            # e.g., /C:/path/to/file or /mnt/c/path/to/file
            parts = path.split('/')
            if len(parts) > 2 and parts[1] and len(parts[1]) == 1 and parts[1].isalpha():
                # Windows path: /E/path... -> E:\path...
                return str(Path(parts[1] + ':/' + '/'.join(parts[2:])))
            # Unix path: /path... -> /path...
            return str(Path(path))
        
        def end_headers(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "public, max-age=3600")
            super().end_headers()
        
        def log_message(self, format, *args):
            pass  # Suppress server logs
    
    server = HTTPServer(("127.0.0.1", port), RootHTTPRequestHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    time.sleep(0.1)  # Give server time to start
    return server, port


def _stop_cache_server(server: HTTPServer) -> None:
    """Stop the cache HTTP server."""
    try:
        server.shutdown()
        server.server_close()
    except Exception:
        pass


def _convert_to_http_urls(payload: dict, port: int) -> dict:
    """
    Convert absolute file paths in payload to http://localhost:port/ URLs.
    This works with the filesystem root server to allow any local file to be served.
    """
    http_base = f"http://127.0.0.1:{port}"
    
    def convert_path(p: str) -> str:
        if not p:
            return p
        
        # Already an HTTP URL
        if p.startswith("http://") or p.startswith("https://"):
            return p
        
        # Handle file:// URLs
        if p.startswith("file:///"):
            file_path = p[8:].replace("%20", " ")
            if platform.system() != "Windows":
                file_path = "/" + file_path
        # Handle regular posix paths
        elif p:
            file_path = p
        else:
            return p
        
        # Resolve to absolute path
        resolved = str(Path(file_path).resolve()).replace("\\", "/")
        
        # Convert to HTTP URL using filesystem root approach
        if platform.system() == "Windows" and resolved and len(resolved) > 2 and resolved[1] == ':':
            # Windows path: E:/path -> http://localhost:PORT/E/path (no double slash)
            drive = resolved[0]
            path_part = resolved[2:].lstrip('/')
            raw_url = f"{http_base}/{drive}/{path_part}"
            return quote(raw_url, safe=":/")
        else:
            # Unix path: /path -> http://localhost:PORT/path
            raw_url = f"{http_base}{resolved}"
            return quote(raw_url, safe=":/")
    # Convert timeline sources
    for clip in payload.get("timeline", []):
        if "sourcePath" in clip:
            clip["sourcePath"] = convert_path(clip["sourcePath"])
    
    # Convert voiceover and music
    if "voiceoverPath" in payload:
        payload["voiceoverPath"] = convert_path(payload["voiceoverPath"])
    if "musicPath" in payload:
        payload["musicPath"] = convert_path(payload["musicPath"])
    
    return payload


def _manifest_payload(
    timeline_clips: list[TimelineClip],
    subtitle_plan: list[PlannedSegment],
    voiceover_path: Path,
    output_path: Path,
    width: int,
    height: int,
    fps: int,
    music_track: Path | None,
    caption_style: str,
    caption_position_ratio: float | None,
    caption_max_lines: int | None,
    caption_font_scale: float,
    caption_pop_scale: float,
    enable_karaoke_highlight: bool,
) -> dict:
    timeline = []
    for clip in timeline_clips:
        timeline.append(
            {
                "sourcePath": _to_posix_path(clip.source_path),
                "timelineStart": float(clip.timeline_start),
                "timelineEnd": float(clip.timeline_end),
                "sourceStart": None if clip.source_start is None else float(clip.source_start),
                "sourceEnd": None if clip.source_end is None else float(clip.source_end),
            }
        )

    subtitles = []
    for seg in subtitle_plan:
        text = " ".join(str(seg.text or "").split())
        if not text:
            continue
        subtitles.append(
            {
                "start": float(seg.start),
                "end": float(seg.end),
                "text": text,
            }
        )

    duration = 0.0
    if timeline_clips:
        duration = max(duration, max(float(c.timeline_end) for c in timeline_clips))
    if subtitle_plan:
        duration = max(duration, max(float(s.end) for s in subtitle_plan))

    return {
        "version": 1,
        "width": int(width),
        "height": int(height),
        "fps": int(fps),
        "duration": max(0.1, float(duration)),
        "voiceoverPath": _to_posix_path(voiceover_path),
        "musicPath": _to_posix_path(music_track) if music_track else "",
        "timeline": timeline,
        "subtitles": subtitles,
        "captionConfig": {
            "style": str(caption_style or "bold_stroke"),
            "positionRatio": None if caption_position_ratio is None else float(caption_position_ratio),
            "maxLines": None if caption_max_lines is None else int(caption_max_lines),
            "fontScale": float(caption_font_scale),
            "popScale": float(caption_pop_scale),
            "enableKaraoke": bool(enable_karaoke_highlight),
        },
        "outputPath": _to_posix_path(output_path),
    }


def render_video_remotion(
    timeline_clips: list[TimelineClip],
    subtitle_plan: list[PlannedSegment],
    voiceover_path: Path,
    output_path: Path,
    width: int,
    height: int,
    fps: int,
    render_preset: str,
    music_track: Path | None,
    caption_style: str,
    caption_position_ratio: float | None,
    caption_max_lines: int | None,
    caption_font_scale: float,
    caption_pop_scale: float,
    enable_karaoke_highlight: bool,
    log: callable,
) -> bool:
    del render_preset

    if not timeline_clips:
        return False

    npm_bin = _find_npm()
    if not npm_bin:
        log("Remotion unavailable: npm was not found. Falling back to MoviePy renderer.")
        return False

    project_dir = _repo_root() / "remotion_renderer"
    package_json = project_dir / "package.json"
    if not package_json.exists():
        log("Remotion unavailable: remotion project scaffold missing. Falling back to MoviePy renderer.")
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)

    node_modules_ok = (
        (project_dir / "node_modules" / "remotion").exists()
        and (project_dir / "node_modules" / "@remotion" / "cli").exists()
    )
    if not node_modules_ok:
        log("Remotion setup: installing renderer dependencies (one-time).")
        install = subprocess.run(
            [npm_bin, "install", "--no-audit", "--no-fund"],
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            shell=False,
        )
        if install.returncode != 0:
            err = (install.stderr or install.stdout or "npm install failed").strip()
            log(f"Remotion setup failed ({err[:240]}). Falling back to MoviePy renderer.")
            return False

    remotion_cli = _find_remotion_cli(project_dir)
    if not remotion_cli:
        log("Remotion unavailable: local CLI binary missing after install. Falling back to MoviePy renderer.")
        return False

    payload = _manifest_payload(
        timeline_clips=timeline_clips,
        subtitle_plan=subtitle_plan,
        voiceover_path=voiceover_path,
        output_path=output_path,
        width=width,
        height=height,
        fps=fps,
        music_track=music_track,
        caption_style=caption_style,
        caption_position_ratio=caption_position_ratio,
        caption_max_lines=caption_max_lines,
        caption_font_scale=caption_font_scale,
        caption_pop_scale=caption_pop_scale,
        enable_karaoke_highlight=enable_karaoke_highlight,
    )

    # Start HTTP server to serve ALL local files (bypasses file:// sandbox restriction)
    server = None
    port = None
    try:
        server, port = _start_filesystem_server()
        log(f"Remotion: started local HTTP server on port {port} for local file access.")
        payload = _convert_to_http_urls(payload, port)
        
        props_json = json.dumps(payload, ensure_ascii=True)
        concurrency = "2"
        
        cmd = [
            remotion_cli,
            "render",
            "src/index.ts",
            "AutoEditVideo",
            str(output_path),
            "--props",
            props_json,
            "--codec",
            "h264",
            "--crf",
            "18",
            "--concurrency",
            concurrency,
            "--overwrite",
        ]

        log("Render backend: Remotion (quality-focused fast path).")
        run = subprocess.run(
            cmd,
            cwd=str(project_dir),
            capture_output=True,
            text=True,
        )

        if run.returncode != 0:
            err = (run.stderr or run.stdout or "remotion render failed").strip()
            log(f"Remotion render failed ({err[:300]}). Falling back to MoviePy renderer.")
            return False

        if not output_path.exists() or output_path.stat().st_size <= 0:
            log("Remotion render produced no output file. Falling back to MoviePy renderer.")
            return False

        log("Remotion render complete.")
        return True
    
    finally:
        if server:
            _stop_cache_server(server)
