# auto_video_editor Package Guide

Use this file to route questions to the smallest relevant code area.

## Start Points

- GUI trigger path: `app.py` -> `orchestrator.py`
- CLI trigger path: `main.py` -> `orchestrator.py`
- Shared request and timeline types: `models.py`

## What To Open For Common Tasks

- UI controls or defaults:
  - `app.py`

- CLI arguments or command mode:
  - `main.py`

- End-to-end execution order, feature toggles, runtime tuning:
  - `orchestrator.py`

- Batch processing and manifest CSV behavior:
  - `batch_runner.py`

- Transcript generation and segment timing:
  - `transcribe.py`
  - `audio_analyzer.py`

- Scene planning, visual query generation, LLM cache behavior:
  - `planner.py`
  - `ollama_skills.py`

- Clip ranking, repeat suppression, semantic search:
  - `clip_searcher.py`
  - `clip_indexer.py`
  - `matcher.py`

- Stock download or provider selection:
  - `stock_fetcher.py`

- Timeline assembly and cut durations:
  - `assembler.py`

- Beat sync and transition selection:
  - `rhythm.py`
  - `transition_mapper.py`

- Rendering, overlays, FFmpeg integration:
  - `renderer.py`
  - `remotion_renderer.py`
  - `overlays.py`
  - `ffmpeg_setup.py`

- Quality report output:
  - `quality.py`

- Script-to-voiceover generation:
  - `tts.py`

## Public Data Contracts

Before changing function signatures across modules, check dataclasses in `models.py`.
Most cross-module behavior depends on:

- `AutoEditRequest`
- `TranscriptSegment`
- `PlannedSegment`
- `TimelineClip`

## Quick Rule For Future Changes

If a new file becomes a major feature owner, add it to this guide and to `../../docs/CODEBASE_MAP.md`.