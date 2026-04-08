# Codebase Map

This file is a quick index for targeted questions and edits. Start here before opening source files.

## Runtime Entry Points

- GUI app: `src/auto_video_editor/app.py`
- CLI app: `src/auto_video_editor/main.py`
- Main pipeline: `src/auto_video_editor/orchestrator.py`
- Legacy/simple engine path: `src/auto_video_editor/video_engine.py`

## Pipeline Flow

1. Request and settings are built in GUI/CLI (`app.py`, `main.py`) as `AutoEditRequest`.
2. `orchestrator.py` coordinates the full run.
3. Audio analysis and transcript are produced (`audio_analyzer.py`, `transcribe.py`).
4. Scene plan is generated (`planner.py`).
5. Clip candidates are searched and ranked (`clip_searcher.py`, `clip_indexer.py`, `matcher.py`, `stock_fetcher.py`).
6. Timeline is assembled (`assembler.py`).
7. Rhythm and transitions are applied (`rhythm.py`, `transition_mapper.py`).
8. Final video is rendered (`renderer.py` or `remotion_renderer.py`).
9. Quality report is generated (`quality.py`).

## Module Ownership

### Core App Layer

- `app.py`: Tkinter UI, form controls, run triggers for creator mode and batch mode.
- `main.py`: CLI parser and CLI-to-pipeline bridge.
- `models.py`: Shared dataclasses (`AutoEditRequest`, `PlannedSegment`, `TimelineClip`, transcript models).

### Orchestration Layer

- `orchestrator.py`: End-to-end coordination, runtime tuning, fallback logic, logging.
- `batch_runner.py`: Batch voiceover iteration and CSV manifest overrides.

### Planning and Matching Layer

- `planner.py`: Transcript-to-scene planning, optional LLM prompts/caching.
- `matcher.py`: Assigns clips to segments, query helpers, candidate filtering utilities.
- `clip_searcher.py`: Advanced semantic clip search path.
- `clip_indexer.py`: Scene embedding cache/index for local clips.
- `stock_fetcher.py`: External stock acquisition (Pexels/Pixabay/Openverse/other configured paths).
- `ollama_skills.py`: Prompt skill presets for local model behavior shaping.

### Render and Media Layer

- `audio_analyzer.py`: Transcript extraction helpers, RMS/beat analysis.
- `transcribe.py`: Whisper-based transcription with fallback.
- `assembler.py`: Converts selected clips into timeline clips.
- `rhythm.py`: Music selection and beat-aware cut timing.
- `transition_mapper.py`: Transition type and timing mapping.
- `renderer.py`: MoviePy render pipeline.
- `remotion_renderer.py`: Remotion renderer integration path.
- `overlays.py`: Text/logo/progress and visual overlays.
- `quality.py`: Export quality report generation.
- `ffmpeg_setup.py`: FFmpeg/Pillow runtime compatibility setup.
- `tts.py`: Script-to-voiceover generation pipeline.

## Question Routing

- "Why did this clip get picked?" -> `clip_searcher.py`, `matcher.py`, `clip_indexer.py`
- "Why are captions/transcript wrong?" -> `audio_analyzer.py`, `transcribe.py`, `planner.py`
- "Transitions feel off" -> `transition_mapper.py`, `rhythm.py`, `orchestrator.py`
- "Render/export failed" -> `renderer.py`, `remotion_renderer.py`, `ffmpeg_setup.py`, `orchestrator.py`
- "Batch run behavior" -> `batch_runner.py`, `app.py`
- "Quality report metrics" -> `quality.py`
- "Stock fetch policy/source" -> `stock_fetcher.py`
- "LLM planning/rerank behavior" -> `planner.py`, `ollama_skills.py`

## Files Usually Not Needed For Most Questions

- `output/` artifacts and quality reports
- `assets/fonts/` binary assets
- `my/` local environment packages

## Maintenance Rule

When adding a module or changing responsibilities, update this file in the same commit.