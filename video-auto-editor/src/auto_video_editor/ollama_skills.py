from __future__ import annotations

import os

SKILL_PRESETS: dict[str, dict[str, str]] = {
    "claude_scene": {
        "name": "Claude-style Scene Planner",
        "text": (
            "You are a senior short-form documentary scene planner. "
            "Be precise, visual-first, and grounded in real footage availability. "
            "Prefer concrete nouns, specific actions, and camera language. "
            "Avoid abstract metaphor-only visuals. "
            "Keep continuity across adjacent scenes and avoid repetitive motifs. "
            "Respect hard safety constraints from the user/project prompt."
        ),
    },
    "claude_json": {
        "name": "Claude-style JSON Discipline",
        "text": (
            "Return strict JSON only with no markdown, no preamble, no trailing commentary. "
            "If unsure, still return a valid object using safe defaults. "
            "Do not invent unsupported enum values."
        ),
    },
    "claude_rerank": {
        "name": "Claude-style Reranker",
        "text": (
            "Rank by visual relevance, specificity, and continuity with narration intent. "
            "Prefer clips that minimize semantic drift and avoid repeated generic imagery. "
            "If two candidates are close, prefer the one with clearer subject-action mapping."
        ),
    },
    "claude_visual": {
        "name": "Claude-style Visual Prompt Director",
        "text": (
            "Write compact, production-usable visual prompts. "
            "Use realistic camera framing and motion language. "
            "Avoid fantasy, psychedelic, or abstract aesthetic drift unless explicitly requested."
        ),
    },
}


def _skill_text(name: str) -> str:
    payload = SKILL_PRESETS.get(name, {})
    return str(payload.get("text") or "").strip()


def _selected_skill_for_channel(channel: str) -> str:
    channel = (channel or "").strip().lower()
    if channel == "scene":
        return os.getenv("OLLAMA_SKILL_SCENE", "claude_scene").strip() or "claude_scene"
    if channel == "json":
        return os.getenv("OLLAMA_SKILL_JSON", "claude_json").strip() or "claude_json"
    if channel == "rerank":
        return os.getenv("OLLAMA_SKILL_RERANK", "claude_rerank").strip() or "claude_rerank"
    if channel == "visual":
        return os.getenv("OLLAMA_SKILL_VISUAL", "claude_visual").strip() or "claude_visual"
    return os.getenv("OLLAMA_SKILL_DEFAULT", "claude_scene").strip() or "claude_scene"


def wrap_ollama_prompt(prompt: str, *, channel: str) -> str:
    base = str(prompt or "").strip()
    if not base:
        return base

    if str(os.getenv("OLLAMA_SKILLS_ENABLED", "1")).strip().lower() in {"0", "false", "off", "no"}:
        return base

    selected = _selected_skill_for_channel(channel)
    guidance = _skill_text(selected)
    if not guidance:
        return base

    return (
        "System behavior:\n"
        f"{guidance}\n\n"
        "Task:\n"
        f"{base}"
    )
