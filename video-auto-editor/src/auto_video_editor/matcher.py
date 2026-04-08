from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from urllib.request import Request, urlopen

import numpy

from .models import PlannedSegment, TimelineClip, WordToken
from .ollama_skills import wrap_ollama_prompt

# Keep FFmpeg/OpenCV decoder warnings quiet for mildly corrupted H.264 clips.
os.environ.setdefault("IMAGEIO_FFMPEG_LOGLEVEL", "error")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")


def _decode_ffmpeg_params() -> list[str]:
    return [
        "-loglevel",
        "error",
        "-fflags",
        "+discardcorrupt",
        "-err_detect",
        "ignore_err",
    ]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
STOP_WORDS = {
    "and",
    "about",
    "after",
    "again",
    "also",
    "are",
    "because",
    "been",
    "can",
    "for",
    "from",
    "have",
    "how",
    "in",
    "into",
    "its",
    "just",
    "like",
    "make",
    "more",
    "not",
    "our",
    "over",
    "should",
    "some",
    "such",
    "than",
    "the",
    "them",
    "that",
    "their",
    "there",
    "they",
    "this",
    "those",
    "too",
    "use",
    "very",
    "what",
    "with",
    "would",
    "you",
    "okay",
    "ok",
    "seen",
    "thought",
    "check",
    "double",
    "all",
    "but",
    "had",
    "even",
    "days",
    "day",
    "six",
    "button",
    "follow",
    "hit",
    "dropped",
    "drop",
    "subscribe",
    "watch",
    "really",
    "im",
    "ive",
    "id",
    "is",
    "am",
    "was",
    "up",
    "on",
    "at",
    "be",
    "get",
    "got",
    "as",
    "to",
    "by",
    "it",
    "do",
    "go",
    "or",
    "if",
    "when",
    "then",
    "every",
    "everything",
    "something",
    "anything",
    "nothing",
    "fact",
    "facts",
    "certainly",
    "maybe",
    "perhaps",
    "word",
    "words",
    "speak",
    "speaks",
    "doesnt",
    "dont",
    "didnt",
    "cant",
    "couldnt",
    "wont",
    "wouldnt",
    "shouldnt",
    "ago",
    "few",
    "theyll",
    "youre",
    "weve",
    "youll",
    "almost",
    "ever",
    "hey",
    "literally",
    "uh",
    "um",
    "hmm",
    "huh",
    "yeah",
    "yep",
    "nope",
    "kinda",
    "sorta",
    "gonna",
    "wanna",
}
NON_VISUAL_TERMS = {
    "memory",
    "grief",
    "love",
    "loved",
    "ones",
    "silently",
    "funeral",
    "human",
    "emotion",
    "emotions",
    "separate",
    "right",
    "place",
    "want",
    "learn",
    "theyll",
    "youre",
    "doesnt",
    "not",
}
GENERIC_STYLE_TERMS = {
    "cinematic",
    "documentary",
    "natural",
    "outdoor",
    "outdoors",
    "wildlife",
    "light",
    "sunlight",
    "logo",
    "text",
    "glow",
    "broll",
    "4k",
}
NATURE_TERMS = {
    "nature",
    "wild",
    "wildlife",
    "forest",
    "desert",
    "ocean",
    "river",
    "mountain",
    "animal",
    "animals",
    "bird",
    "birds",
    "insect",
    "insects",
    "earth",
    "outdoor",
    "outdoors",
}
OFF_THEME_TERMS = {
    "office",
    "meeting",
    "business",
    "corporate",
    "finance",
    "laptop",
    "computer",
    "keyboard",
    "city",
    "urban",
    "traffic",
}
HIGH_VALUE_SUBJECT_TERMS = {
    "beetle",
    "darkling",
    "ant",
    "spider",
    "lizard",
    "snake",
    "penguin",
    "elephant",
    "dolphin",
    "whale",
    "shark",
    "lion",
    "tiger",
    "bear",
    "eagle",
    "wolf",
    "fox",
    "giraffe",
    "zebra",
    "rhino",
    "gorilla",
    "monkey",
    "bird",
    "deer",
    "insect",
    "animal",
}
OVERUSED_VISUAL_TERMS = {
    "eye",
    "eyes",
    "face",
    "faces",
    "portrait",
    "hue",
    "color",
    "colours",
    "colors",
}
BLOCKED_VISUAL_TERMS = {
    "rainbow",
    "prism",
    "prismatic",
    "iridescent",
    "multicolor",
    "multicolour",
}
BLOCKED_CLIP_FILENAMES = {
    "ai_qwen_3bde511b6708.mp4",
    "openverse_73e4a563-adfd-4aaf-b779-c2c541d76716.jpg",
    "pexels_8496458.mp4",
    "pexels_photo_11334801.jpg",
    "ytcc_rpvwehxjuhk.f399.mp4",
    "ytcc_rpvwehxjuhk.mp4",
    "ytcc_5fkzn5b_xci.f399.mp4",
}
SCIENCE_INTENT_TERMS = {
    "brain",
    "cell",
    "cells",
    "neuron",
    "neurons",
    "circadian",
    "rhythm",
    "melatonin",
    "hormone",
    "biology",
    "biological",
    "medical",
    "anatomy",
    "health",
    "heartbeat",
    "heart",
    "blood",
    "signal",
    "signals",
    "electricity",
    "electrical",
    "nervous",
    "system",
    "systems",
    "hydration",
    "dehydration",
    "cytoplasm",
    "molecule",
    "molecules",
    "dna",
}
SCIENCE_VISUAL_TERMS = {
    "brain",
    "cell",
    "cells",
    "neuron",
    "neurons",
    "synapse",
    "medical",
    "hospital",
    "doctor",
    "lab",
    "laboratory",
    "microscope",
    "science",
    "biology",
    "anatomy",
    "skeleton",
    "heartbeat",
    "heart",
    "blood",
    "molecule",
    "molecules",
    "dna",
    "clock",
    "sleep",
    "light",
    "water",
    "macro",
    "abstract",
}
COMPOUND_SUBJECT_HEADS = {
    "beetle",
    "penguin",
    "elephant",
    "dolphin",
    "whale",
    "shark",
    "lion",
    "tiger",
    "bear",
    "eagle",
    "wolf",
    "fox",
    "giraffe",
    "zebra",
    "rhino",
    "gorilla",
    "monkey",
    "bird",
    "deer",
    "insect",
    "ant",
    "spider",
    "lizard",
    "snake",
}
MAX_MATCH_CANDIDATES = 120
MAX_USES_PER_CLIP = 2
EARLY_UNIQUE_SCENES = 10
WOMEN_TERMS = {
    "woman",
    "women",
    "female",
    "girl",
    "girls",
    "lady",
    "ladies",
    "mother",
    "mom",
    "wife",
    "bride",
    "her",
    "she",
}
WOMEN_TERMS_PATTERN = re.compile(r"\b(woman|women|female|girl|girls|lady|ladies|mother|mom|wife|bride|she|her)\b")
TALKING_HEAD_TERMS = {
    "talking",
    "speaking",
    "speaker",
    "interview",
    "podcast",
    "vlog",
    "microphone",
    "mouth",
    "lips",
    "dialog",
    "dialogue",
    "narrator",
    "speech",
    "talk",
}
TALKING_HEAD_PATTERN = re.compile(
    r"\b(talking head|interview|podcast|vlog|speaker|speaking|talking|narrator|microphone|dialogue?)\b"
)
FACE_TERMS = {
    "face",
    "faces",
    "portrait",
    "portraits",
    "headshot",
    "headshots",
    "selfie",
    "closeup",
    "close-up",
    "child",
    "children",
    "kid",
    "kids",
    "baby",
    "babies",
    "toddler",
    "toddlers",
    "person",
    "people",
    "human",
    "humans",
    "man",
    "men",
    "male",
}
FACE_PATTERN = re.compile(
    r"\b(face|faces|portrait|portraits|headshot|headshots|selfie|close-?up|child|children|kid|kids|baby|babies|toddler|toddlers|person|people|human|humans|man|men|male)\b"
)
VULGAR_TERMS = {
    "nsfw",
    "naked",
    "nude",
    "nudity",
    "topless",
    "shirtless",
    "bare",
    "barechest",
    "bare-chest",
    "torso",
    "lingerie",
    "bra",
    "bikini",
    "swimsuit",
    "underwear",
    "cleavage",
    "sexy",
    "erotic",
    "sensual",
    "hentai",
    "ecchi",
    "pinup",
    "boudoir",
    "fetish",
    "skimpy",
}
VULGAR_PATTERN = re.compile(
    r"\b(nsfw|naked|nude|nudity|topless|shirtless|bare\s*chest|torso|lingerie|bra|bikini|swimsuit|underwear|cleavage|sexy|erotic|sensual|hentai|ecchi|pinup|boudoir|fetish|skimpy|anime\s+(girl|woman))\b"
)

_CLIP_MODEL_CACHE = None
_CLIP_PROCESSOR_CACHE = None
_CLIP_BACKEND_FAILED = False
_EMBEDDER_CACHE = None
_EMBEDDER_BACKEND_FAILED = False
_OLLAMA_RERANK_CACHE: dict[str, list[int]] = {}

OLLAMA_RERANK_MAX_CANDIDATES = 10
OLLAMA_RERANK_MAX_SCENES = 8
OLLAMA_RERANK_MODEL_SETTING = "OLLAMA_RERANK_MODEL"
OLLAMA_RERANK_MODEL_CANDIDATES = ("qwen3:latest",)
_OLLAMA_WORKING_RERANK_MODEL: str | None = None

NLIY_PHRASE = "nature lives in you"
NLIY_ALLOWED_NAME_FRAGMENTS = {
    "nature-lives-in-you-universe",
    "nature-mirror-nature-lives-in-you",
    # Backward-compatible filename variant already present in some libraries.
    "nature-mirror-nature-lives",
}


def suggest_scene_keywords(text: str, max_keywords: int = 4) -> list[str]:
    """Extract keywords from text, prioritizing noun-like words and word frequency.
    
    Higher-weight keywords (e.g., nouns, verbs) appear earlier in the list.
    """
    words = re.findall(r"[a-zA-Z']+", text.lower())
    filtered = [w for w in words if len(w) > 2 and w not in STOP_WORDS and w not in NON_VISUAL_TERMS]
    if not filtered:
        return []

    frequency: dict[str, int] = {}
    for word in filtered:
        frequency[word] = frequency.get(word, 0) + 1

    # Prioritize longer words (likely more specific/meaningful) and higher frequency
    ordered = sorted(
        frequency.items(),
        key=lambda item: (-item[1], -len(item[0]), item[0])
    )
    return [word for word, _ in ordered[:max_keywords]]


def _scene_query(text: str) -> str:
    keywords = suggest_scene_keywords(text, max_keywords=4)
    query = " ".join(keywords)
    if "nature lives in you" in text.lower():
        # Reinforce stock search / matching toward nature-first visuals.
        query = f"nature forest life wellness {query}".strip()
    return query


def _movement_score(clip_text: str) -> float:
    movement_terms = {
        "running",
        "walking",
        "flying",
        "waves",
        "action",
        "dynamic",
        "motion",
        "drone",
        "timelapse",
        "closeup",
        "close-up",
    }
    tokens = _tokenize(clip_text)
    hits = len(tokens.intersection(movement_terms))
    return min(0.35, hits * 0.08)


def _keyword_relevance_score(scene_query: str, clip_text: str) -> float:
    """Score how well a clip matches the scene's keywords.
    
    Weights earlier/more-important keywords more heavily.
    Penalizes clips that have no keyword matches.
    """
    query_keywords = suggest_scene_keywords(scene_query, max_keywords=6)
    clip_tokens = _tokenize(clip_text)
    
    if not query_keywords or not clip_tokens:
        return 0.0
    
    total_score = 0.0
    # Weight earlier keywords more heavily (they're more important)
    for position, kw in enumerate(query_keywords):
        if kw in clip_tokens:
            # Position weight: first keyword worth 0.5, others decay
            position_weight = 1.0 / (1 + position * 0.4)
            total_score += 0.15 * position_weight
    
    # Strong boost if multiple keywords match
    hit_count = sum(1 for kw in query_keywords if kw in clip_tokens)
    if hit_count >= 2:
        total_score += 0.15  # Bonus for diverse keyword coverage
    
    return min(0.75, total_score)


def _keyword_relevance_score_fast(keywords: list[str], clip_tokens: set[str]) -> float:
    """Fast version using pre-computed keywords and tokens. Avoids redundant tokenization."""
    if not keywords or not clip_tokens:
        return 0.0
    
    total_score = 0.0
    # Weight earlier keywords more heavily (they're more important)
    for position, kw in enumerate(keywords):
        if kw in clip_tokens:
            # Position weight: first keyword worth 0.5, others decay
            position_weight = 1.0 / (1 + position * 0.4)
            total_score += 0.15 * position_weight
    
    # Strong boost if multiple keywords match
    hit_count = sum(1 for kw in keywords if kw in clip_tokens)
    if hit_count >= 2:
        total_score += 0.15  # Bonus for diverse keyword coverage
    
    return min(0.75, total_score)


def _theme_alignment_score(scene_query: str, clip_text: str) -> float:
    scene_tokens = _tokenize(scene_query)
    clip_tokens = _tokenize(clip_text)
    if not scene_tokens or not clip_tokens:
        return 0.0

    nature_intent = bool(scene_tokens.intersection(NATURE_TERMS))
    if not nature_intent:
        return 0.0

    nature_hits = len(clip_tokens.intersection(NATURE_TERMS))
    off_theme_hits = len(clip_tokens.intersection(OFF_THEME_TERMS))
    return min(0.36, nature_hits * 0.09) - min(0.24, off_theme_hits * 0.06)


def _theme_alignment_score_fast(scene_tokens: set[str], clip_tokens: set[str]) -> float:
    """Fast version using pre-computed tokens. Avoids redundant tokenization."""
    if not scene_tokens or not clip_tokens:
        return 0.0

    nature_intent = bool(scene_tokens.intersection(NATURE_TERMS))
    if not nature_intent:
        return 0.0

    nature_hits = len(clip_tokens.intersection(NATURE_TERMS))
    off_theme_hits = len(clip_tokens.intersection(OFF_THEME_TERMS))
    return min(0.36, nature_hits * 0.09) - min(0.24, off_theme_hits * 0.06)


def _clip_metadata_text(clip_path: Path) -> str:
    sidecar = clip_path.with_suffix(clip_path.suffix + ".json")
    if not sidecar.exists():
        return ""
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception:
        return ""

    parts = []
    for key in ("provider", "query", "title", "tags"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return " ".join(parts)


def _clip_metadata_dict(clip_path: Path) -> dict:
    sidecar = clip_path.with_suffix(clip_path.suffix + ".json")
    if not sidecar.exists():
        return {}
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _clip_source_hint(clip_path: Path) -> str:
    metadata = _clip_metadata_dict(clip_path)
    provider = str(metadata.get("provider") or "").strip().lower()
    if not provider:
        if "_stock_cache" in str(clip_path):
            return "stock"
        return "local"
    if "pexels" in provider:
        return "pexels"
    if "pixabay" in provider:
        return "pixabay"
    if "openverse" in provider:
        return "openverse"
    if "youtube" in provider:
        return "youtube-cc"
    if "ai" in provider or "ollama" in provider or "qwen" in provider:
        return "ai-qwen"
    return "stock"


def _talking_head_penalty(scene_tokens: set[str], clip_tokens: set[str], clip_text: str) -> float:
    if not clip_tokens:
        return 0.0
    talk_terms = {
        "talking", "speaking", "speaker", "interview", "podcast", "vlog", "voiceover",
        "microphone", "mouth", "lips", "dialog", "dialogue", "narrator", "speech", "said", "say",
    }
    clip_hits = len(clip_tokens.intersection(talk_terms))
    if clip_hits <= 0:
        return 0.0

    if scene_tokens.intersection(talk_terms):
        return -0.02 * clip_hits

    visual_human_terms = {"human", "person", "people", "face", "eyes", "skin", "hand", "hands", "body"}
    if clip_tokens.intersection(visual_human_terms):
        return -0.55 - min(0.25, 0.06 * clip_hits)
    if any(term in clip_text.lower() for term in ("interview", "podcast", "voiceover", "talking head", "speaker")):
        return -0.70
    return -0.40


def _blocked_visual_penalty(clip_tokens: set[str], clip_text: str) -> float:
    if not clip_tokens:
        return 0.0
    if clip_tokens.intersection(BLOCKED_VISUAL_TERMS):
        return -1.35
    lowered = clip_text.lower()
    if any(term in lowered for term in BLOCKED_VISUAL_TERMS):
        return -1.35
    return 0.0


def _source_alignment_bonus(preferred_sources: list[str] | None, clip_source: str) -> float:
    if not preferred_sources:
        return 0.0

    normalized = [str(item).strip().lower() for item in preferred_sources if str(item).strip()]
    if not normalized:
        return 0.0

    if clip_source in normalized:
        rank = normalized.index(clip_source)
        return max(0.0, 0.18 - rank * 0.03)

    if clip_source == "local" and "local" not in normalized:
        return -0.12
    if clip_source != "local" and "local" in normalized:
        return 0.03
    return -0.05


def _clip_description(clip_path: Path) -> str:
    stem_text = re.sub(r"[_\-]+", " ", clip_path.stem.lower())
    metadata_text = _clip_metadata_text(clip_path)
    if metadata_text:
        return f"{metadata_text} {stem_text}".strip()
    return stem_text.strip() or "generic b roll footage"


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return {w for w in words if len(w) > 2 and w not in STOP_WORDS and w not in NON_VISUAL_TERMS}


def _contains_women_subject(clip_tokens: set[str], clip_text: str) -> bool:
    if clip_tokens.intersection(WOMEN_TERMS):
        return True
    return WOMEN_TERMS_PATTERN.search((clip_text or "").lower()) is not None


def _contains_talking_human_subject(clip_tokens: set[str], clip_text: str) -> bool:
    if clip_tokens.intersection(TALKING_HEAD_TERMS):
        return True
    return TALKING_HEAD_PATTERN.search((clip_text or "").lower()) is not None


def _contains_face_or_person_subject(clip_tokens: set[str], clip_text: str) -> bool:
    if clip_tokens.intersection(FACE_TERMS):
        return True
    return FACE_PATTERN.search((clip_text or "").lower()) is not None


def _contains_vulgar_subject(clip_tokens: set[str], clip_text: str) -> bool:
    if clip_tokens.intersection(VULGAR_TERMS):
        return True
    return VULGAR_PATTERN.search((clip_text or "").lower()) is not None


def _normalized_anchor_terms(raw: object) -> list[str]:
    terms: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            token = re.sub(r"\s+", " ", str(item or "")).strip().lower()
            if token and token not in terms:
                terms.append(token)
    return terms


def _normalize_name_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (value or "").strip().lower()).strip("-")


def _nlily_allowed_indices(clip_paths: list[Path]) -> set[int]:
    allowed: set[int] = set()
    for idx, path in enumerate(clip_paths):
        stem_norm = _normalize_name_token(path.stem)
        if any(fragment in stem_norm for fragment in NLIY_ALLOWED_NAME_FRAGMENTS):
            allowed.add(idx)
            continue

        folder_norms = {_normalize_name_token(part) for part in path.parts}
        if _normalize_name_token(NLIY_PHRASE) in folder_norms and (
            "universe" in stem_norm or "mirror" in stem_norm
        ):
            allowed.add(idx)
    return allowed


def _singularize_token(token: str) -> str:
    t = (token or "").strip().lower()
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def _extract_subject_candidates_from_text(text: str, max_terms: int = 8) -> list[str]:
    words = [
        _singularize_token(w)
        for w in re.findall(r"[a-zA-Z']+", (text or "").lower())
    ]
    single_terms: list[str] = []
    for w in words:
        if len(w) < 3 or w in STOP_WORDS:
            continue
        if w in HIGH_VALUE_SUBJECT_TERMS:
            single_terms.append(w)

    phrase_terms: list[str] = []
    for i in range(len(words) - 1):
        left = words[i]
        right = words[i + 1]
        if right in COMPOUND_SUBJECT_HEADS and len(left) >= 4 and left not in STOP_WORDS:
            phrase_terms.append(f"{left} {right}")

    ordered: list[str] = []
    seen: set[str] = set()
    for term in [*phrase_terms, *single_terms]:
        if term in seen:
            continue
        seen.add(term)
        ordered.append(term)
        if len(ordered) >= max_terms:
            break
    return ordered


def _extract_scene_subject_terms(
    scene_text: str,
    scene_query: str,
    anchor_terms: list[str] | None = None,
) -> list[str]:
    extracted = _extract_subject_candidates_from_text(scene_text, max_terms=8)
    extracted.extend(_extract_subject_candidates_from_text(scene_query, max_terms=6))
    extracted.extend(_normalized_anchor_terms(anchor_terms))

    tokens: list[str] = []
    for raw in suggest_scene_keywords(scene_text, max_keywords=8) + suggest_scene_keywords(scene_query, max_keywords=8):
        token = _singularize_token(raw)
        if len(token) < 3 or token in STOP_WORDS or token in NON_VISUAL_TERMS:
            continue
        tokens.append(token)

    subject_terms: list[str] = []
    seen: set[str] = set()
    for term in extracted:
        if term in seen:
            continue
        subject_terms.append(term)
        seen.add(term)

    for token in tokens:
        if token in NON_VISUAL_TERMS or token in GENERIC_STYLE_TERMS:
            continue
        if token in HIGH_VALUE_SUBJECT_TERMS or len(token) >= 6:
            if token in seen:
                continue
            seen.add(token)
            subject_terms.append(token)

    # Remove generic style-only terms so subject matching stays concrete.
    subject_terms = [t for t in subject_terms if t not in GENERIC_STYLE_TERMS]
    return subject_terms[:5]


def _subject_alignment_score(scene_subject_terms: list[str], clip_singular: set[str]) -> float:
    """Strongly reward clips that contain concrete scene subjects, penalize misses."""
    if not scene_subject_terms:
        return 0.0

    required_entities = [
        term for term in scene_subject_terms
        if all(_singularize_token(w) in HIGH_VALUE_SUBJECT_TERMS for w in term.split())
    ]

    match_count = 0
    for term in scene_subject_terms:
        words = [w for w in term.split() if w]
        if not words:
            continue
        if all(_singularize_token(w) in clip_singular for w in words):
            match_count += 1

    # If a concrete species/entity is requested, strongly penalize clips that miss it.
    if required_entities and match_count <= 0:
        return -1.10

    if match_count <= 0:
        return -0.55
    return min(0.80, 0.45 + (match_count - 1) * 0.16)


def _anchor_alignment_score(anchor_terms: list[str], clip_tokens: set[str], clip_text: str) -> float:
    anchors = [term for term in _normalized_anchor_terms(anchor_terms) if term]
    if not anchors:
        return 0.0

    clip_lower = (clip_text or "").lower()
    match_count = 0
    exact_count = 0
    for term in anchors:
        if " " in term:
            if term in clip_lower:
                match_count += 1
                exact_count += 1
                continue
            parts = {_singularize_token(part) for part in re.findall(r"[a-zA-Z']+", term)}
            if parts and parts.issubset(clip_tokens):
                match_count += 1
        else:
            if _singularize_token(term) in clip_tokens:
                match_count += 1

    if match_count <= 0:
        return -1.25
    return min(1.0, 0.45 + (match_count - 1) * 0.18 + exact_count * 0.10)


def _women_presence_penalty(scene_tokens: set[str], clip_tokens: set[str]) -> float:
    """Penalize women-centric clips unless the scene text explicitly asks for that subject."""
    if not clip_tokens.intersection(WOMEN_TERMS):
        return 0.0
    if scene_tokens.intersection(WOMEN_TERMS):
        return 0.0
    return -0.80


def _science_alignment_score_fast(scene_tokens: set[str], clip_tokens: set[str]) -> float:
    """Bias science/health narration away from generic wildlife visuals when possible."""
    intent_hits = len(scene_tokens.intersection(SCIENCE_INTENT_TERMS))
    if intent_hits < 2:
        return 0.0

    science_hits = len(clip_tokens.intersection(SCIENCE_VISUAL_TERMS))
    wildlife_hits = len(clip_tokens.intersection(HIGH_VALUE_SUBJECT_TERMS))

    score = min(0.44, science_hits * 0.11)
    if science_hits <= 0 and wildlife_hits > 0:
        score -= min(0.80, 0.22 * wildlife_hits)
    elif science_hits <= 1 and wildlife_hits >= 3:
        score -= 0.26

    return score


def _lexical_similarity(a: str, b: str) -> float:
    set_a = _tokenize(a)
    set_b = _tokenize(b)
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return intersection / max(1, union)


def _safe_json_object_from_text(text: str) -> dict | None:
    try:
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else None
    except Exception:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _ollama_rerank_shortlist(
    scene_text: str,
    scene_query: str,
    shortlist_descriptions: list[str],
    log: callable | None,
) -> list[int]:
    global _OLLAMA_WORKING_RERANK_MODEL

    if not shortlist_descriptions:
        return []

    cache_key = (
        f"rerank:v1|{scene_text.lower().strip()}|{scene_query.lower().strip()}|"
        + "|".join(shortlist_descriptions)
    )
    cached = _OLLAMA_RERANK_CACHE.get(cache_key)
    if cached is not None:
        return cached

    prompt_lines = [
        "You are selecting the best stock footage candidates for one narration scene.",
        "Return JSON only with this schema: {\"order\":[0,1,2]}",
        "Rules:",
        "- Only include candidate indices from the provided list.",
        "- Rank most visually relevant first.",
        "- Prefer concrete subject and action matches.",
        f"Narration: {scene_text}",
        f"Scene query: {scene_query}",
        "Candidates:",
    ]
    for idx, desc in enumerate(shortlist_descriptions):
        compact = " ".join((desc or "").split())[:180]
        prompt_lines.append(f"{idx}: {compact}")
    prompt = wrap_ollama_prompt("\n".join(prompt_lines), channel="rerank")

    configured_model = os.getenv(OLLAMA_RERANK_MODEL_SETTING, "").strip()
    candidates: list[str] = []
    for model_name in [_OLLAMA_WORKING_RERANK_MODEL, configured_model, *OLLAMA_RERANK_MODEL_CANDIDATES]:
        token = str(model_name or "").strip()
        if token and token not in candidates:
            candidates.append(token)

    parsed: dict | None = None
    for model_name in candidates:
        payload = json.dumps(
            {
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.2, "num_predict": 140},
            }
        ).encode("utf-8")
        try:
            req = Request(
                "http://localhost:11434/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5) as resp:
                response_obj = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue

        raw_text = str(response_obj.get("response") or "").strip()
        parsed_candidate = _safe_json_object_from_text(raw_text)
        if isinstance(parsed_candidate, dict):
            _OLLAMA_WORKING_RERANK_MODEL = model_name
            parsed = parsed_candidate
            break

    if not isinstance(parsed, dict):
        _OLLAMA_RERANK_CACHE[cache_key] = []
        return []

    raw_order = parsed.get("order")
    if not isinstance(raw_order, list):
        _OLLAMA_RERANK_CACHE[cache_key] = []
        return []

    max_idx = len(shortlist_descriptions) - 1
    clean_order: list[int] = []
    seen: set[int] = set()
    for item in raw_order:
        try:
            idx = int(item)
        except Exception:
            continue
        if idx < 0 or idx > max_idx or idx in seen:
            continue
        seen.add(idx)
        clean_order.append(idx)

    _OLLAMA_RERANK_CACHE[cache_key] = clean_order
    if clean_order and log:
        log(f"AI scene rerank: shortlist refined (top={clean_order[0]})")
    return clean_order


def _load_clip_backend(log: callable | None):
    """Load CLIP for actual frame-level visual matching (best quality, free, local).

    Returns (model, processor) or (None, None) if unavailable.
    Requires: pip install transformers torch
    
    Note: CLIP is expensive on CPU (slow frame embedding). On CPU-only systems,
    use sentence-transformers text embedding instead for better speed.
    """
    global _CLIP_MODEL_CACHE, _CLIP_PROCESSOR_CACHE, _CLIP_BACKEND_FAILED
    if _CLIP_MODEL_CACHE is not None and _CLIP_PROCESSOR_CACHE is not None:
        return _CLIP_MODEL_CACHE, _CLIP_PROCESSOR_CACHE
    if _CLIP_BACKEND_FAILED:
        return None, None

    # Skip CLIP on CPU systems: it's very slow on CPU (300+ seconds for 500 frames)
    # Sentence-transformers is much faster for text matching and nearly as accurate.
    try:
        import torch
        if not torch.cuda.is_available():
            if log:
                log("CPU-only system detected; skipping CLIP (slow on CPU). Using sentence-transformers instead.")
            _CLIP_BACKEND_FAILED = True
            return None, None
    except Exception:
        pass

    try:
        from transformers import CLIPModel, CLIPProcessor
        import torch  # noqa: F401
    except ImportError:
        _CLIP_BACKEND_FAILED = True
        if log:
            log("CLIP backend unavailable (pip install transformers torch to enable).")
        return None, None

    try:
        model_name = "openai/clip-vit-base-patch32"
        if log:
            log(f"Loading CLIP visual matcher: {model_name}")
        processor = CLIPProcessor.from_pretrained(model_name)
        model = CLIPModel.from_pretrained(model_name)
        model.eval()
        _CLIP_MODEL_CACHE = model
        _CLIP_PROCESSOR_CACHE = processor
        if log:
            log("CLIP visual matcher ready — matching frames to scene descriptions.")
        return _CLIP_MODEL_CACHE, _CLIP_PROCESSOR_CACHE
    except Exception as exc:
        _CLIP_BACKEND_FAILED = True
        if log:
            log(f"CLIP load failed ({exc}). Falling back to sentence-transformers.")
        return None, None


def _sample_keyframes(path: Path, n: int = 3) -> list:
    """Sample n evenly-spaced frames from a video, or return the image itself."""
    frames: list = []
    try:
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            from PIL import Image
            frames.append(numpy.array(Image.open(str(path)).convert("RGB")))
            return frames
        try:
            from moviepy.editor import VideoFileClip
        except Exception:
            from moviepy import VideoFileClip
        ffmpeg_params = _decode_ffmpeg_params()
        try:
            vc_ctx = VideoFileClip(str(path), audio=False, ffmpeg_params=ffmpeg_params)
        except TypeError:
            vc_ctx = VideoFileClip(str(path), audio=False)
        with vc_ctx as vc:
            dur = float(vc.duration or 0.0)
            if dur <= 0:
                return frames
            # Sample at 25%, 50%, 75% (or fewer if clip is very short).
            positions = [dur * frac for frac in [0.25, 0.50, 0.75][:n]]
            for t in positions:
                t = max(0.0, min(t, dur - 0.05))
                try:
                    frames.append(vc.get_frame(t))
                except Exception:
                    pass
    except Exception:
        pass
    return frames


def _build_clip_image_embedding(model, processor, path: Path, cache_dir: Path):
    """
    CLIP image embedding for a clip, averaged over multiple keyframes.
    Cache key includes both file size and mtime so stale entries are never used.
    Uses model submodules directly to stay compatible across all transformers versions.
    """
    import numpy
    import torch
    from PIL import Image

    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        stat = path.stat()
        cache_key = f"{path.stem}_{stat.st_size}_{int(stat.st_mtime)}"
    except Exception:
        cache_key = path.stem
    cache_file = cache_dir / f"{cache_key}.npy"

    if cache_file.exists():
        try:
            return numpy.load(str(cache_file))
        except Exception:
            cache_file.unlink(missing_ok=True)

    raw_frames = _sample_keyframes(path, n=3)
    if not raw_frames:
        return None

    vecs: list = []
    for frame in raw_frames:
        try:
            pil_img = Image.fromarray(frame)
            pixel_values = processor(images=pil_img, return_tensors="pt").pixel_values
            with torch.no_grad():
                vision_out = model.vision_model(pixel_values=pixel_values)
                feat = model.visual_projection(vision_out.pooler_output)
                feat = feat / feat.norm(dim=-1, keepdim=True)
            vecs.append(feat[0].cpu().numpy())
        except Exception:
            continue

    if not vecs:
        return None

    # Average embeddings across frames, then re-normalise.
    mean_vec = numpy.mean(vecs, axis=0)
    norm = float(numpy.linalg.norm(mean_vec))
    if norm > 1e-6:
        mean_vec = mean_vec / norm

    numpy.save(str(cache_file), mean_vec)
    return mean_vec


def _precompute_clip_embeddings(
    model,
    processor,
    clip_paths: list[Path],
    cache_dir: Path,
    log: callable | None,
) -> list:
    """Encode all clip images once before the matching loop — much faster than per-scene."""
    embeddings: list = []
    cached = missed = 0
    for path in clip_paths:
        vec = _build_clip_image_embedding(model, processor, path, cache_dir)
        embeddings.append(vec)
        if vec is not None:
            cached += 1
        else:
            missed += 1
    if log:
        log(f"CLIP clip embeddings: {cached} encoded, {missed} failed/skipped")
    return embeddings


def _clip_text_embedding(model, processor, text: str):
    """
    Encode a scene query as a CLIP text embedding.
    Uses model submodules directly to stay compatible across all transformers versions.
    """
    import numpy
    import torch
    try:
        tokens = processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        with torch.no_grad():
            text_out = model.text_model(
                input_ids=tokens["input_ids"],
                attention_mask=tokens.get("attention_mask"),
            )
            feat = model.text_projection(text_out.pooler_output)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat[0].cpu().numpy()
    except Exception:
        return None


def _clip_scores_from_embeddings(
    text_vec,
    clip_embeddings: list,
) -> list[float]:
    """Dot-product text vec against pre-computed clip vecs. Returns raw cosine similarities."""
    import numpy
    scores: list[float] = []
    for img_vec in clip_embeddings:
        scores.append(float(numpy.dot(text_vec, img_vec)) if img_vec is not None else 0.0)
    return scores


def _load_embedding_backend(log: callable | None):
    global _EMBEDDER_CACHE, _EMBEDDER_BACKEND_FAILED
    if _EMBEDDER_CACHE is not None:
        return _EMBEDDER_CACHE
    if _EMBEDDER_BACKEND_FAILED:
        return None

    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        _EMBEDDER_BACKEND_FAILED = True
        if log:
            log("AI matcher fallback: sentence-transformers not installed, using keyword overlap.")
        return None

    try:
        model = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as exc:
        _EMBEDDER_BACKEND_FAILED = True
        if log:
            log(f"AI matcher fallback: embedding model unavailable ({exc}), using keyword overlap.")
        return None

    _EMBEDDER_CACHE = model
    if log:
        log("AI matcher: semantic embedding model loaded (all-MiniLM-L6-v2).")
    return _EMBEDDER_CACHE


def _semantic_scores(model, scene_text: str, clip_texts: list[str]) -> list[float]:
    scene_vec = model.encode([scene_text], normalize_embeddings=True)[0]
    clip_vecs = model.encode(clip_texts, normalize_embeddings=True)
    return [float((scene_vec * vec).sum()) for vec in clip_vecs]


def _semantic_clip_vectors(model, clip_texts: list[str]):
    return model.encode(clip_texts, normalize_embeddings=True)


def _semantic_scores_with_clip_vectors(model, scene_text: str, clip_vecs) -> list[float]:
    scene_vec = model.encode([scene_text], normalize_embeddings=True)[0]
    return [float((scene_vec * vec).sum()) for vec in clip_vecs]


def _plan_focus_tokens(plan: list[PlannedSegment]) -> set[str]:
    tokens: set[str] = set()
    for seg in plan[:80]:
        text = (seg.text or "").strip()
        query = (seg.visual_query or "").strip()
        anchors = _normalized_anchor_terms(getattr(seg, "anchor_terms", None))
        for word in suggest_scene_keywords(text, max_keywords=6):
            tokens.add(_singularize_token(word))
        for word in suggest_scene_keywords(query, max_keywords=6):
            tokens.add(_singularize_token(word))
        for anchor in anchors:
            for part in re.findall(r"[a-zA-Z']+", anchor):
                tokens.add(_singularize_token(part))
        for subject in _extract_scene_subject_terms(text, query):
            for part in subject.split():
                tokens.add(_singularize_token(part))
    return {t for t in tokens if t and t not in STOP_WORDS}


def _prune_candidate_pool(
    plan: list[PlannedSegment],
    clip_paths: list[Path],
    clip_descriptions: list[str],
    clip_tokens_list: list[set[str]],
    clip_sources: list[str],
    log: callable | None,
    max_candidates: int = MAX_MATCH_CANDIDATES,
) -> tuple[list[Path], list[str], list[set[str]], list[str]]:
    if len(clip_paths) <= max_candidates:
        return clip_paths, clip_descriptions, clip_tokens_list, clip_sources

    focus_tokens = _plan_focus_tokens(plan)
    if not focus_tokens:
        # Keep newest clips if no textual signal is available.
        ranked_indices = sorted(
            range(len(clip_paths)),
            key=lambda i: clip_paths[i].stat().st_mtime if clip_paths[i].exists() else 0.0,
            reverse=True,
        )
        keep = set(ranked_indices[:max_candidates])
    else:
        scored: list[tuple[float, int]] = []
        for idx, clip_toks in enumerate(clip_tokens_list):
            singular_tokens = {_singularize_token(tok) for tok in clip_toks}
            overlap = len(singular_tokens.intersection(focus_tokens))
            subject_hits = len(singular_tokens.intersection(HIGH_VALUE_SUBJECT_TERMS))
            source_bonus = 0.08 if clip_sources[idx] == "stock" else 0.0
            blacklist_penalty = _blocked_visual_penalty(clip_toks, clip_descriptions[idx])
            score = overlap * 1.0 + subject_hits * 0.45 + source_bonus + blacklist_penalty
            scored.append((score, idx))

        # Keep a stock floor so alternatives are not drowned out by large local pools.
        ranked = sorted(scored, key=lambda x: x[0], reverse=True)
        all_ranked = [idx for _s, idx in ranked]
        stock_ranked = [idx for _s, idx in ranked if clip_sources[idx] == "stock"]
        local_ranked = [idx for _s, idx in ranked if clip_sources[idx] != "stock"]

        desired_stock_floor = max(8, min(32, max_candidates // 2))
        stock_quota = min(len(stock_ranked), desired_stock_floor)
        local_quota = max(0, max_candidates - stock_quota)

        selected_ordered = stock_ranked[:stock_quota] + local_ranked[:local_quota]
        if len(selected_ordered) < max_candidates:
            selected_set = set(selected_ordered)
            for idx in all_ranked:
                if idx in selected_set:
                    continue
                selected_ordered.append(idx)
                selected_set.add(idx)
                if len(selected_ordered) >= max_candidates:
                    break

        keep = set(selected_ordered[:max_candidates])

    selected_paths: list[Path] = []
    selected_desc: list[str] = []
    selected_tokens: list[set[str]] = []
    selected_sources: list[str] = []
    for idx, path in enumerate(clip_paths):
        if idx not in keep:
            continue
        selected_paths.append(path)
        selected_desc.append(clip_descriptions[idx])
        selected_tokens.append(clip_tokens_list[idx])
        selected_sources.append(clip_sources[idx])

    if log:
        local_kept = sum(1 for s in selected_sources if s == "local")
        stock_kept = sum(1 for s in selected_sources if s == "stock")
        log(
            "Clip candidate pruning: "
            f"{len(clip_paths)} -> {len(selected_paths)} "
            f"(local={local_kept}, stock={stock_kept})"
        )
    return selected_paths, selected_desc, selected_tokens, selected_sources


def _enforce_shortlist_source_coverage(
    shortlist_indices: list[int],
    *,
    shortlist_size: int,
    fast_scores: list[float],
    clip_sources: list[str],
    preferred_sources: list[str] | None,
) -> list[int]:
    if not shortlist_indices:
        return shortlist_indices

    available_sources = set(clip_sources)
    normalized_pref = {str(item).strip().lower() for item in (preferred_sources or []) if str(item).strip()}

    wants_stock = bool(normalized_pref.intersection({"pexels", "pixabay", "openverse", "youtube-cc", "ai-qwen", "stock"}))
    wants_local = "local" in normalized_pref

    if wants_stock and not wants_local:
        desired_sources = {"stock"}
    elif wants_local and not wants_stock:
        desired_sources = {"local"}
    else:
        # Mixed/default scenes should keep both pools represented when available.
        desired_sources = {"local", "stock"}

    desired_sources = {src for src in desired_sources if src in available_sources}
    if not desired_sources:
        return shortlist_indices

    selected = list(shortlist_indices)
    selected_set = set(selected)
    selected_sources = {clip_sources[idx] for idx in selected_set if 0 <= idx < len(clip_sources)}

    for source in desired_sources:
        if source in selected_sources:
            continue

        source_candidates = [idx for idx, src in enumerate(clip_sources) if src == source]
        if not source_candidates:
            continue
        best_source_idx = max(source_candidates, key=lambda idx: fast_scores[idx])

        if best_source_idx in selected_set:
            continue

        if len(selected) < shortlist_size:
            selected.append(best_source_idx)
        else:
            worst_pos = min(range(len(selected)), key=lambda pos: fast_scores[selected[pos]])
            selected[worst_pos] = best_source_idx

        selected_set = set(selected)
        selected_sources = {clip_sources[idx] for idx in selected_set if 0 <= idx < len(clip_sources)}

    deduped = sorted(set(selected), key=lambda idx: fast_scores[idx], reverse=True)
    return deduped[:shortlist_size]


def _select_best_index(
    base_scores: list[float],
    usage_count: list[int],
    recent_indices: list[int],
    clip_sources: list[str] | None = None,
    allowed_indices: set[int] | None = None,
) -> int:
    """Select the best clip, heavily favoring variety and balancing local vs. stock footage.
    
    Uses pre-computed sets for O(1) membership tests instead of O(n) list lookups.
    
    Args:
        base_scores: Visual matching scores per clip
        usage_count: How many times each clip has been used
        recent_indices: Recent clip indices used (for recency penalty)
        clip_sources: Source type per clip ('local' or 'stock'), or None if not available
    """
    ranked: list[tuple[float, int]] = []
    
    # Convert to sets for O(1) membership testing (faster than list `in` checks)
    recent_window_set = set(recent_indices[-6:])
    recent_8 = recent_indices[-8:]
    recent_8_set = set(recent_8)
    recent_20_set = set(recent_indices[-20:])
    last_idx = recent_indices[-1] if recent_indices else None
    
    # Count local vs. stock usage in recent selections
    for idx, score in enumerate(base_scores):
        if allowed_indices is not None and idx not in allowed_indices:
            continue
        # Aggressive diversity penalty: exponential growth as usage increases
        # This strongly prevents clip repetition, especially for local clips
        base_diversity_penalty = (usage_count[idx] ** 1.5) * 0.22
        additional_reuse = max(0, usage_count[idx] - 3)
        diversity_penalty = base_diversity_penalty + additional_reuse * 0.35
        
        # Recency penalties - prevent immediate repeats
        if last_idx is not None and idx == last_idx:
            recency_penalty = 1.2  # Strong penalty for immediate repeat
        elif len(recent_indices) >= 2 and idx == recent_indices[-2]:
            recency_penalty = 0.75  # Strong penalty for recent use
        elif idx in recent_window_set:
            recency_penalty = 0.45  # Moderate penalty
        else:
            recency_penalty = 0.0
        
        # Streak penalty: if a clip appears multiple times in the recent window
        # Count manually from small list for efficiency
        recent_hits = recent_8.count(idx)
        streak_penalty = 0.0
        if recent_hits >= 2:
            streak_penalty = 0.35 * (recent_hits - 1)
        
        final_score = score - diversity_penalty - recency_penalty - streak_penalty
        ranked.append((final_score, idx))
    
    ranked.sort(key=lambda item: item[0], reverse=True)
    if not ranked:
        return 0
    
    top_score, top_idx = ranked[0]
    
    # Prefer variety: if top pick is very recent and another is close, pick the fresh one
    if top_idx in recent_window_set:
        for alt_score, alt_idx in ranked[1:8]:
            if alt_idx not in recent_window_set and (top_score - alt_score) <= 0.35:
                return alt_idx
    
    # Avoid immediate A-A repeats unless score gap is very large
    if last_idx is not None and top_idx == last_idx:
        for alt_score, alt_idx in ranked[1:8]:
            if alt_idx != last_idx and (top_score - alt_score) <= 0.50:
                return alt_idx
    
    # If top is recent and good alternatives exist, prefer fresh material
    for alt_score, alt_idx in ranked[1:6]:
        if top_idx in recent_window_set and alt_idx not in recent_window_set and (top_score - alt_score) <= 0.20:
            return alt_idx
    
    return top_idx


def list_video_clips(clips_folder: Path | None) -> list[Path]:
    if clips_folder is None or not clips_folder.exists():
        return []
    ignored_parts = {"_stock_cache", "_clip_cache", "__pycache__", "batch_logs"}
    clips = [
        p
        for p in sorted(clips_folder.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in (VIDEO_EXTENSIONS | IMAGE_EXTENSIONS)
        and not any(part in ignored_parts for part in p.parts)
    ]
    return clips


def _probe_clip_duration_seconds(path: Path) -> float | None:
    try:
        import cv2

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return None
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cap.release()
        if frames > 0.0 and fps > 1e-6:
            return frames / fps
    except Exception:
        pass

    try:
        try:
            from moviepy import VideoFileClip
        except Exception:
            from moviepy.editor import VideoFileClip
        ffmpeg_params = _decode_ffmpeg_params()
        try:
            clip_ctx = VideoFileClip(str(path), audio=False, ffmpeg_params=ffmpeg_params)
        except TypeError:
            clip_ctx = VideoFileClip(str(path), audio=False)
        with clip_ctx as clip:
            duration = float(clip.duration or 0.0)
            return duration if duration > 0.0 else None
    except Exception:
        return None


def _planned_source_window(
    *,
    clip_path: Path,
    scene_idx: int,
    segment_duration: float,
    use_count: int,
    duration_cache: dict[Path, float | None],
    window_history: dict[Path, list[tuple[float, float]]],
) -> tuple[float | None, float | None]:
    if clip_path.suffix.lower() in IMAGE_EXTENSIONS:
        return None, None

    if clip_path not in duration_cache:
        duration_cache[clip_path] = _probe_clip_duration_seconds(clip_path)
    clip_duration = duration_cache.get(clip_path)
    if clip_duration is None or clip_duration <= 0.45:
        return None, None

    needed = max(0.35, float(segment_duration))
    window = min(max(needed * 1.15, 0.95), max(1.10, clip_duration * 0.45))
    if clip_duration <= window + 0.08:
        return 0.0, min(clip_duration, max(0.20, needed))

    usable = max(0.0, clip_duration - window)
    history = window_history.setdefault(clip_path, [])

    # Choose a start that stays far from previously used windows of the same clip.
    # This reduces visual pulsing when the same source is reused later.
    if usable <= 1e-6:
        source_start = 0.0
    else:
        candidate_positions = [usable * (i / 8.0) for i in range(9)]
        seed_key = f"{clip_path.as_posix()}|scene={scene_idx}|use={use_count}|dur={segment_duration:.3f}"
        seed_val = int(hashlib.sha1(seed_key.encode("utf-8")).hexdigest()[:8], 16)
        seeded_bias = (seed_val / 0xFFFFFFFF) * usable
        candidate_positions.append(seeded_bias)

        def _nearest_distance(pos: float) -> float:
            if not history:
                return float("inf")
            return min(abs(pos - prev_start) for prev_start, _prev_end in history)

        source_start = max(candidate_positions, key=lambda pos: _nearest_distance(pos))

    source_end = min(clip_duration, source_start + max(window, needed + 0.06))
    history.append((float(max(0.0, source_start)), float(max(source_start + 0.10, source_end))))
    if len(history) > 10:
        del history[:-10]
    return float(max(0.0, source_start)), float(max(source_start + 0.10, source_end))


def _build_visual_plan(plan: list[PlannedSegment]) -> tuple[list[PlannedSegment], list[int]]:
    """Return (visual_plan, plan_indices) where plan_indices[j] is the plan index for visual_plan[j]."""
    if not plan:
        return [], []

    visual: list[PlannedSegment] = []
    plan_indices: list[int] = []

    def _list_flash_segments(seg: PlannedSegment) -> list[PlannedSegment]:
        # Temporarily disabled: listed words should not force extra rapid scene cuts.
        _ = seg
        return []

    for plan_idx, seg in enumerate(plan):
        seg_start = float(seg.start)
        seg_end = float(seg.end)
        seg_dur = max(0.45, seg_end - seg_start)

        flashes = _list_flash_segments(seg)
        if flashes:
            for fseg in flashes:
                visual.append(fseg)
                plan_indices.append(plan_idx)
            continue

        # Keep scene changes frequent and transcript-aligned.
        if seg_dur <= 1.9:
            visual.append(
                PlannedSegment(
                    start=seg_start,
                    end=seg_end,
                    text=seg.text,
                    duration=seg_dur,
                    transition_after=seg.transition_after,
                    transition_seconds=seg.transition_seconds,
                    emphasis=seg.emphasis,
                    highlight_phrase=seg.highlight_phrase,
                    emphasis_words=seg.emphasis_words,
                    visual_query=seg.visual_query,
                    emotion=seg.emotion,
                    pacing=seg.pacing,
                    transition_type=seg.transition_type,
                    clip_length_seconds=max(0.9, min(float(seg.clip_length_seconds), 1.9)),
                    preferred_sources=seg.preferred_sources,
                    anchor_terms=seg.anchor_terms,
                )
            )
            plan_indices.append(plan_idx)
            continue

        # Split long segments so static gaps stay low.
        parts = max(2, int(math.ceil(seg_dur / 1.6)))
        part_dur = seg_dur / parts
        for i in range(parts):
            ps = seg_start + i * part_dur
            pe = seg_end if i == parts - 1 else ps + part_dur
            visual.append(
                PlannedSegment(
                    start=ps,
                    end=pe,
                    text=seg.text,
                    duration=max(0.45, pe - ps),
                    transition_after=True,
                    transition_seconds=max(0.10, min(float(seg.transition_seconds), 0.20)),
                    emphasis=seg.emphasis,
                    highlight_phrase=seg.highlight_phrase,
                    emphasis_words=seg.emphasis_words,
                    visual_query=seg.visual_query,
                    emotion=seg.emotion,
                    pacing=seg.pacing,
                    transition_type=seg.transition_type,
                    clip_length_seconds=max(0.9, min(float(seg.clip_length_seconds), 1.6)),
                    preferred_sources=seg.preferred_sources,
                    anchor_terms=seg.anchor_terms,
                )
            )
            plan_indices.append(plan_idx)

    return visual, plan_indices


def assign_clips(
    plan: list[PlannedSegment],
    clip_paths: list[Path],
    log: callable | None = None,
    scene_shortlist: int = 28,
    avoid_clip_repetition: bool = True,
    clip_repeat_cooldown: int = 8,
    strict_no_repeat_within_scenes: int = 0,
    strict_relevance_guard: bool = False,
    min_scene_relevance_score: float = 0.24,
) -> list[TimelineClip]:
    if not plan or not clip_paths:
        return []

    filtered_clip_paths = [
        path
        for path in clip_paths
        if path.name.strip().lower() not in BLOCKED_CLIP_FILENAMES
    ]
    if log and len(filtered_clip_paths) != len(clip_paths):
        removed = len(clip_paths) - len(filtered_clip_paths)
        log(f"Clip filter: blocked {removed} disallowed clip file(s) by name.")
    clip_paths = filtered_clip_paths
    if not clip_paths:
        return []

    clip_descriptions = [_clip_description(path) for path in clip_paths]
    clip_tokens_list = [_tokenize(desc) for desc in clip_descriptions]
    keep_indices = [
        idx
        for idx, (clip_toks, clip_desc) in enumerate(zip(clip_tokens_list, clip_descriptions))
        if not _contains_women_subject(clip_toks, clip_desc)
    ]
    if len(keep_indices) != len(clip_paths):
        removed = len(clip_paths) - len(keep_indices)
        if log:
            log(f"Clip filter: blocked {removed} women-related clip(s) by metadata/text.")
        clip_paths = [clip_paths[idx] for idx in keep_indices]
        clip_descriptions = [clip_descriptions[idx] for idx in keep_indices]
        clip_tokens_list = [clip_tokens_list[idx] for idx in keep_indices]

    keep_indices = [
        idx
        for idx, (clip_toks, clip_desc) in enumerate(zip(clip_tokens_list, clip_descriptions))
        if not _contains_talking_human_subject(clip_toks, clip_desc)
    ]
    if len(keep_indices) != len(clip_paths):
        removed = len(clip_paths) - len(keep_indices)
        if log:
            log(f"Clip filter: blocked {removed} talking-human clip(s) by metadata/text.")
        clip_paths = [clip_paths[idx] for idx in keep_indices]
        clip_descriptions = [clip_descriptions[idx] for idx in keep_indices]
        clip_tokens_list = [clip_tokens_list[idx] for idx in keep_indices]

    keep_indices = [
        idx
        for idx, (clip_toks, clip_desc) in enumerate(zip(clip_tokens_list, clip_descriptions))
        if not _contains_face_or_person_subject(clip_toks, clip_desc)
    ]
    if len(keep_indices) != len(clip_paths):
        removed = len(clip_paths) - len(keep_indices)
        if log:
            log(f"Clip filter: blocked {removed} face/person clip(s) by metadata/text.")
        clip_paths = [clip_paths[idx] for idx in keep_indices]
        clip_descriptions = [clip_descriptions[idx] for idx in keep_indices]
        clip_tokens_list = [clip_tokens_list[idx] for idx in keep_indices]

    keep_indices = [
        idx
        for idx, (clip_toks, clip_desc) in enumerate(zip(clip_tokens_list, clip_descriptions))
        if not _contains_vulgar_subject(clip_toks, clip_desc)
    ]
    if len(keep_indices) != len(clip_paths):
        removed = len(clip_paths) - len(keep_indices)
        if log:
            log(f"Clip filter: blocked {removed} vulgar/sexualized clip(s) by metadata/text.")
        clip_paths = [clip_paths[idx] for idx in keep_indices]
        clip_descriptions = [clip_descriptions[idx] for idx in keep_indices]
        clip_tokens_list = [clip_tokens_list[idx] for idx in keep_indices]
    if not clip_paths:
        return []

    visual_plan, plan_indices = _build_visual_plan(plan)
    if not visual_plan:
        return []

    # Pre-compute all clip singular tokens once to avoid redundant tokenization
    clip_singular_tokens_list = [{_singularize_token(tok) for tok in toks} for toks in clip_tokens_list]
    clip_source_hints = [_clip_source_hint(path) for path in clip_paths]

    nliy_allowed_indices = _nlily_allowed_indices(clip_paths)
    if log and nliy_allowed_indices:
        names = ", ".join(clip_paths[i].name for i in sorted(nliy_allowed_indices))
        log(f"Nature-Lives-In-You scene rule active with clips: {names}")

    # Determine which clips are local vs. stock (stock clips typically in _stock_cache)
    clip_sources = ["stock" if "_stock_cache" in str(path) else "local" for path in clip_paths]
    clip_paths, clip_descriptions, clip_tokens_list, clip_sources = _prune_candidate_pool(
        plan=visual_plan,
        clip_paths=clip_paths,
        clip_descriptions=clip_descriptions,
        clip_tokens_list=clip_tokens_list,
        clip_sources=clip_sources,
        log=log,
    )
    clip_singular_tokens_list = [{_singularize_token(tok) for tok in toks} for toks in clip_tokens_list]
    clip_source_hints = [_clip_source_hint(path) for path in clip_paths]

    # Resolve cache dir relative to the selected clip pool.
    clip_cache_dir = clip_paths[0].parent / "_clip_cache"

    local_indices = {idx for idx, source in enumerate(clip_sources) if source == "local"}
    stock_indices = {idx for idx, source in enumerate(clip_sources) if source == "stock"}
    ai_qwen_indices = {idx for idx, hint in enumerate(clip_source_hints) if hint == "ai-qwen"}

    strict_relevance_floor = max(-0.2, min(0.85, float(min_scene_relevance_score)))

    # Tier 1: CLIP visual matching with lazy per-scene embedding (runtime-friendly).
    clip_model, clip_processor = _load_clip_backend(log)
    clip_embeddings: list = [None for _ in clip_paths]

    # Tier 2: sentence-transformers text embedding (fallback when CLIP unavailable).
    embedder = None if clip_model is not None else _load_embedding_backend(log)
    semantic_clip_vecs = _semantic_clip_vectors(embedder, clip_descriptions) if embedder is not None else None

    if clip_model is not None:
        backend = "clip"
    elif embedder is not None:
        backend = "sentence-transformers"
    else:
        backend = "keyword"
    if log:
        log(f"B-roll matching backend: {backend}")
        if clip_model is not None:
            log(
                "CLIP runtime mode: lazy embedding on scene shortlist "
                f"(k={max(8, min(int(scene_shortlist), len(clip_paths)))})"
            )
        if avoid_clip_repetition:
            strict_window = max(0, int(strict_no_repeat_within_scenes))
            log(
                "Clip repetition guard: enabled "
                f"(cooldown={max(2, int(clip_repeat_cooldown))}, strict_window={strict_window})"
            )

    timeline: list[TimelineClip] = []
    usage_count = [0 for _ in clip_paths]
    recent_indices: list[int] = []
    duration_cache: dict[Path, float | None] = {}
    source_window_history: dict[Path, list[tuple[float, float]]] = {}
    cursor = 0.0
    dynamic_max_uses = MAX_USES_PER_CLIP
    ollama_rerank_budget = max(0, min(OLLAMA_RERANK_MAX_SCENES, len(visual_plan) // 2))
    strict_window = max(0, int(strict_no_repeat_within_scenes))

    for scene_idx, (segment, pidx) in enumerate(zip(visual_plan, plan_indices), start=1):
        import numpy

        scene_text = (segment.text or "").strip() or "voiceover"
        scene_query = (segment.visual_query or "").strip() or _scene_query(scene_text)
        scene_anchor_terms = _normalized_anchor_terms(getattr(segment, "anchor_terms", None))
        
        # Cache keywords for this scene (used in logging and scoring)
        scene_keywords = suggest_scene_keywords(scene_text)
        scene_query_tokens = _tokenize(scene_query)
        scene_subject_terms = _extract_scene_subject_terms(scene_text, scene_query, scene_anchor_terms)
        enforce_nliy = NLIY_PHRASE in scene_text.lower() or NLIY_PHRASE in scene_query.lower()
        preferred_sources = [str(item).strip().lower() for item in (segment.preferred_sources or []) if str(item).strip()]

        # Penalize overused visual motifs from the recent window (e.g., repeated eyes/faces/colors).
        recent_term_counts: dict[str, int] = {}
        for ridx in recent_indices[-8:]:
            for tok in clip_tokens_list[ridx]:
                if tok in OVERUSED_VISUAL_TERMS:
                    recent_term_counts[tok] = recent_term_counts.get(tok, 0) + 1
        overused_terms = {tok for tok, count in recent_term_counts.items() if count >= 2}

        def _content_repeat_penalty(clip_tokens: set[str]) -> float:
            if not overused_terms:
                return 0.0
            overlap = len(clip_tokens.intersection(overused_terms))
            if overlap <= 0:
                return 0.0
            return -min(0.36, 0.18 * overlap)

        movement_terms = {"running", "walking", "flying", "waves", "action", "dynamic", "motion", "drone", "timelapse", "closeup", "close-up"}

        # Fast metadata pass first: shortlist the most plausible candidates.
        fast_scores = []
        fast_subject_scores = [0.0] * len(clip_paths)
        fast_anchor_scores = [0.0] * len(clip_paths)
        for idx, (clip_toks, clip_singular_toks) in enumerate(zip(clip_tokens_list, clip_singular_tokens_list)):
            movement_score = min(0.35, len(clip_toks.intersection(movement_terms)) * 0.08)
            kw_score = _keyword_relevance_score_fast(scene_keywords, clip_toks)
            theme_score = _theme_alignment_score_fast(scene_query_tokens, clip_toks)
            subject_score = _subject_alignment_score(scene_subject_terms, clip_singular_toks)
            anchor_score = _anchor_alignment_score(scene_anchor_terms, clip_toks, clip_descriptions[idx])
            fast_subject_scores[idx] = subject_score
            fast_anchor_scores[idx] = anchor_score
            science_score = _science_alignment_score_fast(scene_query_tokens, clip_toks)
            talk_penalty = _talking_head_penalty(scene_query_tokens, clip_toks, clip_descriptions[idx])
            source_bonus = _source_alignment_bonus(preferred_sources, clip_source_hints[idx])
            repeat_penalty = _content_repeat_penalty(clip_toks)
            blocked_penalty = _blocked_visual_penalty(clip_toks, clip_descriptions[idx])
            fast_scores.append(
                movement_score * 0.35
                + kw_score * 0.75
                + theme_score * 0.35
                + subject_score * 0.85
                + anchor_score * 1.10
                + science_score * 0.80
                + talk_penalty
                + source_bonus
                + repeat_penalty
                + blocked_penalty
            )

        shortlist_size = max(8, min(int(scene_shortlist), len(clip_paths)))
        shortlist_indices = sorted(
            range(len(fast_scores)),
            key=lambda idx: fast_scores[idx],
            reverse=True,
        )[:shortlist_size]
        shortlist_indices = _enforce_shortlist_source_coverage(
            shortlist_indices,
            shortlist_size=shortlist_size,
            fast_scores=fast_scores,
            clip_sources=clip_sources,
            preferred_sources=preferred_sources,
        )
        shortlist_set = set(shortlist_indices)

        if ollama_rerank_budget > 0 and shortlist_indices:
            ai_candidates = shortlist_indices[: max(1, min(OLLAMA_RERANK_MAX_CANDIDATES, len(shortlist_indices)))]
            ai_descriptions = [clip_descriptions[idx] for idx in ai_candidates]
            ai_order = _ollama_rerank_shortlist(scene_text, scene_query, ai_descriptions, log=log)
            if ai_order:
                ai_boost_map = {
                    ai_candidates[local_idx]: max(0.0, 0.18 - rank * 0.02)
                    for rank, local_idx in enumerate(ai_order)
                    if 0 <= local_idx < len(ai_candidates)
                }
                for candidate_idx, bonus in ai_boost_map.items():
                    fast_scores[candidate_idx] += bonus
                shortlist_indices = sorted(
                    range(len(fast_scores)),
                    key=lambda idx: fast_scores[idx],
                    reverse=True,
                )[:shortlist_size]
                shortlist_indices = _enforce_shortlist_source_coverage(
                    shortlist_indices,
                    shortlist_size=shortlist_size,
                    fast_scores=fast_scores,
                    clip_sources=clip_sources,
                    preferred_sources=preferred_sources,
                )
                shortlist_set = set(shortlist_indices)
                ollama_rerank_budget -= 1

        if clip_model is not None:
            text_vec = _clip_text_embedding(clip_model, clip_processor, scene_query)
            base_scores = [0.0] * len(clip_paths)
            if text_vec is not None:
                raw_scores: dict[int, float] = {}
                for idx in shortlist_indices:
                    vec = clip_embeddings[idx]
                    if vec is None:
                        vec = _build_clip_image_embedding(
                            clip_model,
                            clip_processor,
                            clip_paths[idx],
                            clip_cache_dir,
                        )
                        clip_embeddings[idx] = vec
                    raw_scores[idx] = float(numpy.dot(text_vec, vec)) if vec is not None else 0.0

                if raw_scores:
                    min_s = min(raw_scores.values())
                    max_s = max(raw_scores.values())
                    spread = max(max_s - min_s, 1e-6)
                    for idx, value in raw_scores.items():
                        base_scores[idx] = (value - min_s) / spread

        elif embedder is not None:
            base_scores = _semantic_scores_with_clip_vectors(embedder, scene_query, semantic_clip_vecs)
        else:
            base_scores = [_lexical_similarity(scene_query, desc) for desc in clip_descriptions]

        # Blend normalised visual score with metadata signals.
        # Fast path: when CLIP is active, score only shortlist entries.
        scores = [float("-inf")] * len(clip_paths)
        score_indices = shortlist_indices if clip_model is not None else list(range(len(clip_paths)))
        for idx in score_indices:
            base = base_scores[idx]
            clip_toks = clip_tokens_list[idx]
            clip_singular_toks = clip_singular_tokens_list[idx]
            fast_score = fast_scores[idx]

            movement_score = min(0.35, len(clip_toks.intersection(movement_terms)) * 0.08)
            kw_score = _keyword_relevance_score_fast(scene_keywords, clip_toks)
            theme_score = _theme_alignment_score_fast(scene_query_tokens, clip_toks)
            subject_score = _subject_alignment_score(scene_subject_terms, clip_singular_toks)
            anchor_score = _anchor_alignment_score(scene_anchor_terms, clip_toks, clip_descriptions[idx])
            science_score = _science_alignment_score_fast(scene_query_tokens, clip_toks)
            women_penalty = _women_presence_penalty(scene_query_tokens, clip_toks)
            talk_penalty = _talking_head_penalty(scene_query_tokens, clip_toks, clip_descriptions[idx])
            source_bonus = _source_alignment_bonus(preferred_sources, clip_source_hints[idx])
            repeat_penalty = _content_repeat_penalty(clip_toks)
            blocked_penalty = _blocked_visual_penalty(clip_toks, clip_descriptions[idx])

            hard_anchor_miss_penalty = 0.0
            if scene_anchor_terms and anchor_score <= -1.0:
                hard_anchor_miss_penalty = -0.70

            scores[idx] = (
                base * 0.45
                + movement_score * 0.30
                + kw_score * 0.55
                + theme_score * 0.35
                + subject_score * 1.08
                + anchor_score * 1.15
                + science_score
                + fast_score * 0.12
                + women_penalty
                + talk_penalty
                + source_bonus
                + repeat_penalty
                + blocked_penalty
                + hard_anchor_miss_penalty
            )

        preferred_pool: str | None = None
        local_best = max((scores[i] for i in local_indices), default=float("-inf"))
        stock_best = max((scores[i] for i in stock_indices), default=float("-inf"))
        if local_best != float("-inf") and stock_best != float("-inf"):
            if stock_best >= local_best + 0.06:
                preferred_pool = "stock"
            elif local_best >= stock_best + 0.06:
                preferred_pool = "local"

        shortlist_allowed = shortlist_set if clip_model is not None else None
        stock_allowed = stock_indices.intersection(shortlist_set) if clip_model is not None else stock_indices
        local_allowed = local_indices.intersection(shortlist_set) if clip_model is not None else local_indices

        all_allowed = set(shortlist_allowed) if shortlist_allowed is not None else set(range(len(scores)))

        def _pool_best(candidate_pool: set[int]) -> float:
            finite_scores = [scores[idx] for idx in candidate_pool if scores[idx] != float("-inf")]
            return max(finite_scores) if finite_scores else float("-inf")

        def _repeat_safe_pool(candidate_pool: set[int]) -> set[int]:
            if not avoid_clip_repetition:
                return set(candidate_pool)

            best_any = _pool_best(candidate_pool)
            if best_any == float("-inf"):
                return set(candidate_pool)

            # Hard cap to prevent excessive looping of the same clip.
            capped = {idx for idx in candidate_pool if usage_count[idx] < dynamic_max_uses}
            if capped:
                candidate_pool = capped
                best_any = _pool_best(candidate_pool)

            # During the opening scenes, force fresh clips when available (stricter threshold).
            if scene_idx <= EARLY_UNIQUE_SCENES:
                early_unused = {idx for idx in candidate_pool if usage_count[idx] == 0}
                if early_unused:
                    return early_unused

            # Use unseen clips first. Only allow reuse once all candidates have been seen.
            unused = {idx for idx in candidate_pool if usage_count[idx] == 0}
            if unused:
                return unused

            # Strict policy: block clips seen within the last N scenes when alternatives exist.
            if strict_window > 0 and recent_indices:
                strict_recent = set(recent_indices[-strict_window:])
                strict_filtered = {idx for idx in candidate_pool if idx not in strict_recent}
                if strict_filtered:
                    return strict_filtered

            cooldown = max(2, int(clip_repeat_cooldown))
            recent_block = set(recent_indices[-cooldown:])
            cooled = {idx for idx in candidate_pool if idx not in recent_block}
            if cooled:
                best_cooled = _pool_best(cooled)
                # Stricter cooldown threshold: 0.15 instead of 0.30.
                if best_any - best_cooled <= 0.15:
                    return cooled

            # If the pool is tiny and exhausted, allow fallback to keep pipeline moving.
            return set(candidate_pool)

        stock_allowed = _repeat_safe_pool(set(stock_allowed)) if stock_allowed else set()
        local_allowed = _repeat_safe_pool(set(local_allowed)) if local_allowed else set()
        global_allowed = _repeat_safe_pool(all_allowed)

        # Keep source usage balanced when both pools are competitive.
        if stock_allowed and local_allowed:
            recent_window = recent_indices[-10:]
            recent_stock = sum(1 for ridx in recent_window if ridx in stock_indices)
            recent_local = sum(1 for ridx in recent_window if ridx in local_indices)
            stock_head = _pool_best(stock_allowed)
            local_head = _pool_best(local_allowed)
            if recent_stock + 1 < recent_local and stock_head >= local_head - 0.18:
                preferred_pool = "stock"
            elif recent_local + 1 < recent_stock and local_head >= stock_head - 0.18:
                preferred_pool = "local"

        if enforce_nliy and nliy_allowed_indices:
            forced = set(nliy_allowed_indices)
            if clip_model is not None:
                forced = forced.intersection(shortlist_set)
            finite_forced = {idx for idx in forced if scores[idx] != float("-inf")}
            if finite_forced:
                global_allowed = finite_forced
                stock_allowed = finite_forced.intersection(stock_indices)
                local_allowed = finite_forced.intersection(local_indices)
                preferred_pool = None
            elif log:
                log("Nature-Lives-In-You rule had no finite candidates in shortlist; using normal matching fallback.")

        if preferred_pool == "stock" and stock_allowed:
            chosen_idx = _select_best_index(
                scores,
                usage_count,
                recent_indices,
                clip_sources,
                allowed_indices=stock_allowed,
            )
        elif preferred_pool == "local" and local_allowed:
            chosen_idx = _select_best_index(
                scores,
                usage_count,
                recent_indices,
                clip_sources,
                allowed_indices=local_allowed,
            )
        else:
            chosen_idx = _select_best_index(
                scores,
                usage_count,
                recent_indices,
                clip_sources,
                allowed_indices=global_allowed,
            )

        # Freshness rescue for CLIP shortlist saturation:
        # if strict-window is active and pick is too recent, expand selection to full pool using fast scores.
        if avoid_clip_repetition and strict_window > 0 and recent_indices:
            strict_recent = set(recent_indices[-strict_window:])
            if chosen_idx in strict_recent:
                global_non_recent = [
                    idx for idx in range(len(clip_paths))
                    if idx not in strict_recent
                ]
                if global_non_recent:
                    alt_idx = max(global_non_recent, key=lambda idx: fast_scores[idx])
                    if (fast_scores[chosen_idx] - fast_scores[alt_idx]) <= 0.28:
                        chosen_idx = alt_idx

        # Never hard-repeat the exact same clip back-to-back (strict: no quality escape hatch).
        if recent_indices:
            last_idx = recent_indices[-1]
            if chosen_idx == last_idx:
                alternates = [idx for idx in global_allowed if idx != last_idx and scores[idx] != float("-inf")]
                if alternates:
                    alt_idx = max(alternates, key=lambda idx: scores[idx])
                    # No escape hatch: always prefer alternative over exact back-to-back.
                    chosen_idx = alt_idx

        # Prevent 3-in-a-row (strict: no quality escape hatch).
        if len(recent_indices) >= 2 and recent_indices[-1] == recent_indices[-2] == chosen_idx:
            alternates = [idx for idx in global_allowed if idx != chosen_idx and scores[idx] != float("-inf")]
            if alternates:
                alt_idx = max(alternates, key=lambda idx: scores[idx])
                # No escape hatch: always prevent 3-in-a-row for clip variety.
                chosen_idx = alt_idx

        # Prevent 2-in-a-row when same clip reappears after 1-2 scenes (soft streak control).
        if len(recent_indices) >= 1:
            last_two = recent_indices[-2:] if len(recent_indices) >= 2 else [recent_indices[-1]]
            if chosen_idx in last_two:
                alternates = [idx for idx in global_allowed if idx != chosen_idx and scores[idx] != float("-inf")]
                if alternates:
                    alt_idx = max(alternates, key=lambda idx: scores[idx])
                    # Allow reuse only if alternative is slightly weaker (<=0.20 gap for soft enforcement).
                    if (scores[chosen_idx] - scores[alt_idx]) <= 0.20:
                        chosen_idx = alt_idx

        # Quality override: avoid extremely weak semantic picks caused by repetition rules.
        if avoid_clip_repetition and global_allowed:
            finite_allowed = [idx for idx in global_allowed if scores[idx] != float("-inf")]
            if finite_allowed:
                best_idx = max(finite_allowed, key=lambda idx: scores[idx])
                if scores[chosen_idx] < 0.10 and (scores[best_idx] - scores[chosen_idx]) >= 0.55:
                    chosen_idx = best_idx

            # Hard rescue: if repetition rules collapse quality, allow best-scoring shortlist/global clip.
            finite_all = [idx for idx, score in enumerate(scores) if score != float("-inf")]
            if finite_all:
                abs_best_idx = max(finite_all, key=lambda idx: scores[idx])
                quality_drop = scores[abs_best_idx] - scores[chosen_idx]
                if scores[chosen_idx] < -0.20 and quality_drop >= 0.95:
                    # Prefer a non-immediate-repeat rescue when available and close in quality.
                    alt_non_repeat = [
                        idx for idx in finite_all
                        if (not recent_indices or idx != recent_indices[-1])
                    ]
                    if alt_non_repeat:
                        alt_idx = max(alt_non_repeat, key=lambda idx: scores[idx])
                        if (scores[abs_best_idx] - scores[alt_idx]) <= 0.25:
                            chosen_idx = alt_idx
                        else:
                            chosen_idx = abs_best_idx
                    else:
                        chosen_idx = abs_best_idx

        # Relevance rescue: if selected clip poorly matches subjects/anchors, prefer a semantically aligned alternative.
        if global_allowed:
            relevance_candidates = [
                idx
                for idx in global_allowed
                if scores[idx] != float("-inf")
                and (fast_subject_scores[idx] >= 0.22 or fast_anchor_scores[idx] >= 0.18)
            ]
            if relevance_candidates:
                best_relevant_idx = max(relevance_candidates, key=lambda idx: scores[idx])
                chosen_weak = (scores[chosen_idx] < 0.18) or (
                    scene_anchor_terms and fast_anchor_scores[chosen_idx] < 0.05
                )
                if chosen_weak and scores[best_relevant_idx] >= scores[chosen_idx] - 0.12:
                    chosen_idx = best_relevant_idx

        # FINAL ENFORCEMENT: Verify chosen clip does not violate strict no-repeat rules.
        # Even after quality override, enforce: no back-to-back, no 3-in-a-row, no within-2-scenes.
        if avoid_clip_repetition and (recent_indices or len(recent_indices) >= 2):
            # Check back-to-back
            if recent_indices and chosen_idx == recent_indices[-1]:
                alternates = [idx for idx in global_allowed if idx != chosen_idx and scores[idx] != float("-inf")]
                if alternates:
                    chosen_idx = max(alternates, key=lambda idx: scores[idx])
            
            # Check 3-in-a-row after potential back-to-back swap
            if len(recent_indices) >= 2 and recent_indices[-1] == recent_indices[-2] == chosen_idx:
                alternates = [idx for idx in global_allowed if idx != chosen_idx and scores[idx] != float("-inf")]
                if alternates:
                    chosen_idx = max(alternates, key=lambda idx: scores[idx])
            
            # Check within-2-scenes
            if len(recent_indices) >= 1:
                last_two = recent_indices[-2:] if len(recent_indices) >= 2 else [recent_indices[-1]]
                if chosen_idx in last_two:
                    alternates = [idx for idx in global_allowed if idx != chosen_idx and scores[idx] != float("-inf")]
                    if alternates:
                        chosen_idx = max(alternates, key=lambda idx: scores[idx])

            # Enforce strict window as a hard block when alternatives exist.
            if strict_window > 0 and recent_indices:
                strict_recent = set(recent_indices[-strict_window:])
                if chosen_idx in strict_recent:
                    alternates = [
                        idx
                        for idx in global_allowed
                        if idx not in strict_recent and scores[idx] != float("-inf")
                    ]
                    if alternates:
                        chosen_idx = max(alternates, key=lambda idx: scores[idx])

            # Prefer clips not used yet unless the pool is fully exhausted.
            if usage_count[chosen_idx] > 0:
                fresh_alternates = [
                    idx
                    for idx in global_allowed
                    if usage_count[idx] == 0 and scores[idx] != float("-inf")
                ]
                if fresh_alternates:
                    chosen_idx = max(fresh_alternates, key=lambda idx: scores[idx])

        # Strict relevance guard: when scene confidence is low across pools, prefer AI-generated fallback clip.
        if strict_relevance_guard and global_allowed:
            finite_global = [idx for idx in global_allowed if scores[idx] != float("-inf")]
            finite_local = [idx for idx in local_allowed if scores[idx] != float("-inf")]
            finite_stock = [idx for idx in stock_allowed if scores[idx] != float("-inf")]
            best_global_scene = max((scores[idx] for idx in finite_global), default=float("-inf"))

            best_local_scene = max((scores[idx] for idx in finite_local), default=float("-inf"))
            best_stock_scene = max((scores[idx] for idx in finite_stock), default=float("-inf"))
            both_weak = False
            if best_local_scene != float("-inf") and best_stock_scene != float("-inf"):
                both_weak = (
                    best_local_scene < strict_relevance_floor
                    and best_stock_scene < strict_relevance_floor
                )
            elif best_global_scene != float("-inf"):
                both_weak = best_global_scene < strict_relevance_floor

            if both_weak:
                ai_candidates = [
                    idx
                    for idx in finite_global
                    if idx in ai_qwen_indices
                ]
                if ai_candidates:
                    best_ai = max(ai_candidates, key=lambda idx: scores[idx])
                    if (
                        best_ai != chosen_idx
                        and scores[best_ai] >= scores[chosen_idx] - 0.25
                    ):
                        if log:
                            log(
                                f"Scene {scene_idx}: strict relevance guard switched to ai-qwen fallback "
                                f"(threshold={strict_relevance_floor:.2f}, local={best_local_scene:.3f}, stock={best_stock_scene:.3f})"
                            )
                        chosen_idx = best_ai

        # Keep image usage balanced so the video does not feel like static-card bursts.
        if avoid_clip_repetition and clip_paths[chosen_idx].suffix.lower() in IMAGE_EXTENSIONS:
            image_streak = 0
            for prev_idx in reversed(recent_indices):
                if clip_paths[prev_idx].suffix.lower() in IMAGE_EXTENSIONS:
                    image_streak += 1
                else:
                    break
            if image_streak >= 1:
                non_image_alts = [
                    idx
                    for idx in global_allowed
                    if clip_paths[idx].suffix.lower() not in IMAGE_EXTENSIONS and scores[idx] != float("-inf")
                ]
                if non_image_alts:
                    alt_idx = max(non_image_alts, key=lambda idx: scores[idx])
                    if (scores[chosen_idx] - scores[alt_idx]) <= 0.35:
                        chosen_idx = alt_idx

        clip_path = clip_paths[chosen_idx]
        usage_count[chosen_idx] += 1
        recent_indices.append(chosen_idx)
        source_start, source_end = _planned_source_window(
            clip_path=clip_path,
            scene_idx=scene_idx,
            segment_duration=segment.duration,
            use_count=usage_count[chosen_idx],
            duration_cache=duration_cache,
            window_history=source_window_history,
        )

        if log:
            score_str = f"{scores[chosen_idx]:.3f}" if scores else "?"
            log(
                f"Scene {scene_idx}: [{backend}={score_str}] "
                f"keywords={', '.join(scene_keywords)} | "
                f"subjects={', '.join(scene_subject_terms)} | "
                f"query='{scene_query}' | emotion={segment.emotion} | "
                f"shortlist={len(shortlist_set)} | "
                f"nliy-rule={'on' if (enforce_nliy and nliy_allowed_indices) else 'off'} | "
                f"source-check(local={local_best:.3f}, stock={stock_best:.3f}, preferred={preferred_pool or 'mixed'}) | "
                f"chosen={clip_path.name} ({clip_sources[chosen_idx]})"
            )

        end = cursor + segment.duration
        timeline.append(
            TimelineClip(
                source_path=clip_path,
                timeline_start=cursor,
                timeline_end=end,
                source_start=source_start,
                source_end=source_end,
                transition_after=segment.transition_after,
                transition_seconds=segment.transition_seconds,
                transition_type=segment.transition_type,
                emotion=segment.emotion,
                plan_idx=pidx,
            )
        )
        cursor = end

    if log and timeline:
        by_name: dict[str, int] = {}
        for clip in timeline:
            key = clip.source_path.name
            by_name[key] = by_name.get(key, 0) + 1
        repeated = sorted((name, count) for name, count in by_name.items() if count > 1)
        if repeated:
            sample = ", ".join(f"{name}x{count}" for name, count in repeated[:8])
            log(f"Repeat audit: repeated clips={len(repeated)} | {sample}")
        else:
            log("Repeat audit: no repeated clips in final timeline.")

    return timeline


def find_low_confidence_segments(
    plan: list[PlannedSegment],
    clip_paths: list[Path],
    log: callable | None = None,
    min_best_score: float = 0.60,
    max_segments: int = 10,
    scene_shortlist: int = 28,
) -> list[PlannedSegment]:
    """Return segments where local clip pool appears weak for the planned scene query.

    This is used to decide whether stock fetching is needed when local clips exist.
    """
    if not plan:
        return []
    if not clip_paths:
        return list(plan[: max(1, int(max_segments))])

    visual_plan, _plan_indices = _build_visual_plan(plan)
    if not visual_plan:
        return []

    clip_descriptions = [_clip_description(path) for path in clip_paths]
    clip_tokens_list = [_tokenize(desc) for desc in clip_descriptions]
    keep_indices = [
        idx
        for idx, (clip_toks, clip_desc) in enumerate(zip(clip_tokens_list, clip_descriptions))
        if not _contains_women_subject(clip_toks, clip_desc)
    ]
    if len(keep_indices) != len(clip_paths):
        removed = len(clip_paths) - len(keep_indices)
        if log:
            log(f"Clip filter: blocked {removed} women-related clip(s) by metadata/text.")
        clip_paths = [clip_paths[idx] for idx in keep_indices]
        clip_descriptions = [clip_descriptions[idx] for idx in keep_indices]
        clip_tokens_list = [clip_tokens_list[idx] for idx in keep_indices]

    keep_indices = [
        idx
        for idx, (clip_toks, clip_desc) in enumerate(zip(clip_tokens_list, clip_descriptions))
        if not _contains_talking_human_subject(clip_toks, clip_desc)
    ]
    if len(keep_indices) != len(clip_paths):
        removed = len(clip_paths) - len(keep_indices)
        if log:
            log(f"Clip filter: blocked {removed} talking-human clip(s) by metadata/text.")
        clip_paths = [clip_paths[idx] for idx in keep_indices]
        clip_descriptions = [clip_descriptions[idx] for idx in keep_indices]
        clip_tokens_list = [clip_tokens_list[idx] for idx in keep_indices]

    keep_indices = [
        idx
        for idx, (clip_toks, clip_desc) in enumerate(zip(clip_tokens_list, clip_descriptions))
        if not _contains_face_or_person_subject(clip_toks, clip_desc)
    ]
    if len(keep_indices) != len(clip_paths):
        removed = len(clip_paths) - len(keep_indices)
        if log:
            log(f"Clip filter: blocked {removed} face/person clip(s) by metadata/text.")
        clip_paths = [clip_paths[idx] for idx in keep_indices]
        clip_descriptions = [clip_descriptions[idx] for idx in keep_indices]
        clip_tokens_list = [clip_tokens_list[idx] for idx in keep_indices]

    keep_indices = [
        idx
        for idx, (clip_toks, clip_desc) in enumerate(zip(clip_tokens_list, clip_descriptions))
        if not _contains_vulgar_subject(clip_toks, clip_desc)
    ]
    if len(keep_indices) != len(clip_paths):
        removed = len(clip_paths) - len(keep_indices)
        if log:
            log(f"Clip filter: blocked {removed} vulgar/sexualized clip(s) by metadata/text.")
        clip_paths = [clip_paths[idx] for idx in keep_indices]
        clip_descriptions = [clip_descriptions[idx] for idx in keep_indices]
        clip_tokens_list = [clip_tokens_list[idx] for idx in keep_indices]
    if not clip_paths:
        return list(plan[: max(1, int(max_segments))])

    clip_singular_tokens_list = [{_singularize_token(tok) for tok in toks} for toks in clip_tokens_list]
    clip_sources = ["stock" if "_stock_cache" in str(path) else "local" for path in clip_paths]
    clip_source_hints = [_clip_source_hint(path) for path in clip_paths]
    clip_paths, clip_descriptions, clip_tokens_list, clip_sources = _prune_candidate_pool(
        plan=visual_plan,
        clip_paths=clip_paths,
        clip_descriptions=clip_descriptions,
        clip_tokens_list=clip_tokens_list,
        clip_sources=clip_sources,
        log=log,
        max_candidates=80,
    )
    clip_singular_tokens_list = [{_singularize_token(tok) for tok in toks} for toks in clip_tokens_list]

    # Keep low-confidence scan lightweight: avoid CLIP frame encoding here.
    embedder = _load_embedding_backend(log)
    semantic_clip_vecs = _semantic_clip_vectors(embedder, clip_descriptions) if embedder is not None else None
    backend = "sentence-transformers" if embedder is not None else "keyword"

    low_confidence: list[PlannedSegment] = []
    seen_queries: set[str] = set()
    scores_seen: list[float] = []
    movement_terms = {"running", "walking", "flying", "waves", "action", "dynamic", "motion", "drone", "timelapse", "closeup", "close-up"}

    for segment in visual_plan:
        scene_text = (segment.text or "").strip() or "voiceover"
        scene_query = (segment.visual_query or "").strip() or _scene_query(scene_text)
        scene_anchor_terms = _normalized_anchor_terms(getattr(segment, "anchor_terms", None))
        
        # Cache for this scene
        scene_keywords = suggest_scene_keywords(scene_text)
        scene_query_tokens = _tokenize(scene_query)
        scene_subject_terms = _extract_scene_subject_terms(scene_text, scene_query, scene_anchor_terms)
        preferred_sources = [str(item).strip().lower() for item in (segment.preferred_sources or []) if str(item).strip()]

        if embedder is not None:
            base_scores = _semantic_scores_with_clip_vectors(embedder, scene_query, semantic_clip_vecs)
        else:
            base_scores = [_lexical_similarity(scene_query, desc) for desc in clip_descriptions]

        shortlist_size = max(8, min(int(scene_shortlist), len(clip_paths)))
        fast_scores = []
        for idx, (clip_toks, clip_singular_toks) in enumerate(zip(clip_tokens_list, clip_singular_tokens_list)):
            movement_score = min(0.35, len(clip_toks.intersection(movement_terms)) * 0.08)
            kw_score = _keyword_relevance_score_fast(scene_keywords, clip_toks)
            theme_score = _theme_alignment_score_fast(scene_query_tokens, clip_toks)
            subject_score = _subject_alignment_score(scene_subject_terms, clip_singular_toks)
            anchor_score = _anchor_alignment_score(scene_anchor_terms, clip_toks, clip_descriptions[idx])
            science_score = _science_alignment_score_fast(scene_query_tokens, clip_toks)
            talk_penalty = _talking_head_penalty(scene_query_tokens, clip_toks, clip_descriptions[idx])
            source_bonus = _source_alignment_bonus(preferred_sources, clip_source_hints[idx])
            blocked_penalty = _blocked_visual_penalty(clip_toks, clip_descriptions[idx])
            fast_scores.append(
                movement_score * 0.35
                + kw_score * 0.75
                + theme_score * 0.35
                + subject_score * 0.85
                + anchor_score * 1.10
                + science_score * 0.80
                + talk_penalty
                + source_bonus
                + blocked_penalty
            )

        shortlist_indices = sorted(
            range(len(fast_scores)),
            key=lambda idx: fast_scores[idx],
            reverse=True,
        )[:shortlist_size]
        shortlist_set = set(shortlist_indices)

        # Efficient scoring with pre-computed tokens
        scores = []
        for idx, (base, clip_toks, clip_singular_toks, fast_score) in enumerate(
            zip(base_scores, clip_tokens_list, clip_singular_tokens_list, fast_scores)
        ):
            if idx not in shortlist_set:
                continue
            movement_score = min(0.35, len(clip_toks.intersection(movement_terms)) * 0.08)
            kw_score = _keyword_relevance_score_fast(scene_keywords, clip_toks)
            theme_score = _theme_alignment_score_fast(scene_query_tokens, clip_toks)
            subject_score = _subject_alignment_score(scene_subject_terms, clip_singular_toks)
            science_score = _science_alignment_score_fast(scene_query_tokens, clip_toks)
            women_penalty = _women_presence_penalty(scene_query_tokens, clip_toks)
            talk_penalty = _talking_head_penalty(scene_query_tokens, clip_toks, clip_descriptions[idx])
            source_bonus = _source_alignment_bonus(preferred_sources, clip_source_hints[idx])
            blocked_penalty = _blocked_visual_penalty(clip_toks, clip_descriptions[idx])
            scores.append(
                base * 0.4
                + movement_score * 0.4
                + kw_score * 0.4
                + theme_score * 0.4
                + subject_score
                + science_score
                + fast_score * 0.2
                + women_penalty
                + talk_penalty
                + source_bonus
                + blocked_penalty
            )
        best = max(scores) if scores else 0.0
        scores_seen.append(best)

        if best < float(min_best_score):
            query_key = scene_query.lower().strip()
            if query_key in seen_queries:
                continue
            seen_queries.add(query_key)
            low_confidence.append(segment)
            if len(low_confidence) >= max(1, int(max_segments)):
                break

    if log:
        avg_best = (sum(scores_seen) / len(scores_seen)) if scores_seen else 0.0
        log(
            "Local coverage scan: "
            f"backend={backend} | avg-best-score={avg_best:.3f} | "
            f"weak-scenes={len(low_confidence)}"
        )

    return low_confidence
