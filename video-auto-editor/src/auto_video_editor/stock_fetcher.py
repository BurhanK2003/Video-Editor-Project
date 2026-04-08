from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .models import PlannedSegment
from .ollama_skills import wrap_ollama_prompt

STOP_WORDS = {
    "about",
    "after",
    "again",
    "also",
    "been",
    "from",
    "have",
    "into",
    "just",
    "like",
    "more",
    "over",
    "some",
    "than",
    "that",
    "their",
    "there",
    "they",
    "this",
    "those",
    "very",
    "voiceover",
    "with",
    "would",
}
TRANSCRIPT_FILLER_TOKENS = {
    "ever",
    "hey",
    "literally",
    "uh",
    "um",
    "hmm",
    "huh",
    "okay",
    "ok",
    "yeah",
    "yep",
    "nope",
    "like",
    "just",
    "really",
    "kinda",
    "sorta",
    "gonna",
    "wanna",
    "it's",
    "i'm",
    "you're",
    "we're",
    "they're",
}
TRANSCRIPT_TOKEN_FIXUPS = {
    "bkeeding": "bleeding",
    "bleeeding": "bleeding",
    "gkacier": "glacier",
    "glaciar": "glacier",
    "antartica": "antarctica",
    "nephorns": "nephrons",
}
DEFAULT_QUERIES = ["wildlife", "nature outdoors", "animals"]
SCIENCE_QUERY_TEMPLATES = [
    "human heart beat ecg monitor closeup vertical",
    "brain neuron activity medical animation vertical",
    "blood flow artery medical scan vertical",
    "biology cell microscopy laboratory closeup vertical",
    "nervous system signals body diagram vertical",
    "circadian rhythm sleep daylight clock concept vertical",
]
SCIENCE_TOKENS = {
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
    "hydration",
    "dehydration",
    "cytoplasm",
    "molecule",
    "molecules",
    "dna",
    "sleep",
    "clock",
    "glacier",
    "ice",
    "antarctica",
    "bleeding",
    "falls",
    "waterfall",
    "kidney",
    "nephron",
    "nephrons",
}
MIN_DOWNLOADS_PER_KEYWORD = 1
MAX_RESULTS_PER_KEYWORD = 5
MAX_DOWNLOADS_PER_KEYWORD = 5
USER_AGENT = "local-auto-video-editor/1.0"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SEED_FETCH_PER_PROVIDER = 6
MAX_PROVIDER_QUERY_SLICE = 6
YTDLP_COOKIES_FILE_SETTING = "YTDLP_COOKIES_FILE"
OLLAMA_MEDIA_MODEL_SETTING = "OLLAMA_MEDIA_MODEL"
OLLAMA_MEDIA_MODEL_CANDIDATES = ("qwen3:latest",)
OLLAMA_VISUAL_PROMPT_MODE_SETTING = "OLLAMA_VISUAL_PROMPT_MODE"
ALLOW_YOUTUBE_CC_STOCK_FETCH_SETTING = "ALLOW_YOUTUBE_CC_STOCK_FETCH"
_OLLAMA_MEDIA_AVAILABLE: bool | None = None
_OLLAMA_WORKING_MEDIA_MODEL: str | None = None
_OLLAMA_VISUAL_PROMPT_CACHE: dict[str, str] = {}
_OLLAMA_VISUAL_PROMPT_STATE: dict[str, int | str | bool] = {
    "mode": "",
    "used": 0,
    "misses": 0,
    "disabled": False,
}

_QUERY_NOISE_TOKENS = {
    "cinematic",
    "broll",
    "b-roll",
    "4k",
    "uhd",
    "video",
    "footage",
    "stock",
    "thi",
    "thats",
    "heres",
    "doesnt",
    "dont",
}
DISALLOWED_AI_FILENAMES = {
    "ai_qwen_3bde511b6708.mp4",
}
WOMEN_EXCLUSION_TERMS = {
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
    "she",
    "her",
}
WOMEN_EXCLUSION_PATTERN = re.compile(r"\b(woman|women|female|girl|girls|lady|ladies|mother|mom|wife|bride|she|her)\b")
TALKING_HUMAN_EXCLUSION_TERMS = {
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
    "talking-head",
}
TALKING_HUMAN_EXCLUSION_PATTERN = re.compile(
    r"\b(talking head|interview|podcast|vlog|speaker|speaking|talking|narrator|microphone|dialogue?)\b"
)
FACE_EXCLUSION_TERMS = {
    "face",
    "faces",
    "portrait",
    "portraits",
    "headshot",
    "headshots",
    "selfie",
    "closeup",
    "close-up",
    "close ups",
    "close-ups",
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
    "woman",
    "women",
    "girl",
    "girls",
    "man",
    "men",
}
FACE_EXCLUSION_PATTERN = re.compile(
    r"\b(face|faces|portrait|portraits|headshot|headshots|selfie|close-?up|child|children|kid|kids|baby|babies|toddler|toddlers|person|people|human|humans|woman|women|girl|girls|man|men)\b"
)
VULGAR_EXCLUSION_TERMS = {
    "nsfw",
    "naked",
    "nude",
    "nudity",
    "topless",
    "shirtless",
    "barechest",
    "bare-chest",
    "bare",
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
VULGAR_EXCLUSION_PATTERN = re.compile(
    r"\b(nsfw|naked|nude|nudity|topless|shirtless|bare\s*chest|torso|lingerie|bra|bikini|swimsuit|underwear|cleavage|sexy|erotic|sensual|hentai|ecchi|pinup|boudoir|fetish|skimpy|anime\s+(girl|woman))\b"
)

_NEGATIVE_GUARD_PATTERN = re.compile(
    r"\b(?:no|without|exclude(?:d)?|excluding)\s+"
    r"(?:women?|female|girls?|lad(?:y|ies)|mother|mom|wife|bride|"
    r"talk(?:ing)?|speaking|speaker|interview|podcast|vlog|microphone|narrator|dialog(?:ue)?|"
    r"face|faces|portrait|portraits|headshot|headshots|selfie|close-?up|"
    r"child(?:ren)?|kid(?:s)?|bab(?:y|ies)|toddler(?:s)?|person|people|human(?:s)?|"
    r"nsfw|naked|nude|nudity|topless|shirtless|bare\s*chest|torso|lingerie|bra|bikini|swimsuit|underwear|cleavage|"
    r"sexy|erotic|sensual|hentai|ecchi|pinup|boudoir|fetish|skimpy)\b"
)


def _metadata_text_for_filters(metadata: dict) -> str:
    raw = " ".join(
        [
            str(metadata.get("query") or ""),
            str(metadata.get("title") or ""),
            str(metadata.get("tags") or ""),
        ]
    ).lower()
    # Remove negated constraints so phrases like "no people" do not look like positive hits.
    cleaned = _NEGATIVE_GUARD_PATTERN.sub(" ", raw)
    return " ".join(cleaned.split())


def _metadata_mentions_excluded_women_terms(metadata: dict) -> bool:
    text = _metadata_text_for_filters(metadata)
    if not text.strip():
        return False
    if WOMEN_EXCLUSION_PATTERN.search(text):
        return True
    words = set(re.findall(r"[a-zA-Z']+", text))
    return bool(words.intersection(WOMEN_EXCLUSION_TERMS))


def _metadata_mentions_talking_human_terms(metadata: dict) -> bool:
    text = _metadata_text_for_filters(metadata)
    if not text.strip():
        return False
    if TALKING_HUMAN_EXCLUSION_PATTERN.search(text):
        return True
    words = set(re.findall(r"[a-zA-Z']+", text))
    return bool(words.intersection(TALKING_HUMAN_EXCLUSION_TERMS))


def _metadata_mentions_face_terms(metadata: dict) -> bool:
    text = _metadata_text_for_filters(metadata)
    if not text.strip():
        return False
    if FACE_EXCLUSION_PATTERN.search(text):
        return True
    words = set(re.findall(r"[a-zA-Z']+", text))
    return bool(words.intersection(FACE_EXCLUSION_TERMS))


def _metadata_mentions_vulgar_terms(metadata: dict) -> bool:
    text = _metadata_text_for_filters(metadata)
    if not text.strip():
        return False
    if VULGAR_EXCLUSION_PATTERN.search(text):
        return True
    words = set(re.findall(r"[a-zA-Z']+", text))
    return bool(words.intersection(VULGAR_EXCLUSION_TERMS))


def _clean_query_text(query: str) -> str:
    raw_tokens = [
        TRANSCRIPT_TOKEN_FIXUPS.get(tok, tok)
        for tok in re.findall(r"[a-zA-Z']+", (query or "").lower())
    ]
    tokens = [tok.replace("'", "") for tok in raw_tokens]
    kept = [
        t
        for t in tokens
        if len(t) >= 3
        and t not in _QUERY_NOISE_TOKENS
        and t not in STOP_WORDS
        and t not in TRANSCRIPT_FILLER_TOKENS
        and t not in {"its", "im", "youre", "were", "theyre"}
    ]
    if not kept:
        return "nature"
    return " ".join(kept[:8]).strip()


def _extract_transcript_focus_phrases(plan: list[PlannedSegment], max_phrases: int = 6) -> list[str]:
    corpus = " ".join(
        " ".join([str(seg.text or ""), str(seg.visual_query or "")]).strip()
        for seg in plan[:30]
    ).lower()
    if not corpus.strip():
        return []

    phrase_scores: dict[str, float] = {}

    # Prefer explicit "X phenomenon" phrasing when transcript uses it.
    for m in re.finditer(r"([a-zA-Z']+\s+[a-zA-Z']+)\s+phenomenon", corpus):
        phrase = _clean_query_text(m.group(1))
        if phrase and phrase != "nature":
            phrase_scores[phrase] = phrase_scores.get(phrase, 0.0) + 3.0

    raw_tokens = [
        TRANSCRIPT_TOKEN_FIXUPS.get(tok, tok)
        for tok in re.findall(r"[a-zA-Z']+", corpus)
    ]
    tokens = [tok.replace("'", "") for tok in raw_tokens]
    tokens = [
        t for t in tokens
        if len(t) >= 3
        and t not in STOP_WORDS
        and t not in TRANSCRIPT_FILLER_TOKENS
        and t not in _QUERY_NOISE_TOKENS
    ]

    if len(tokens) < 2:
        return []

    for idx in range(len(tokens) - 1):
        a = tokens[idx]
        b = tokens[idx + 1]
        phrase = _clean_query_text(f"{a} {b}")
        if not phrase or phrase == "nature":
            continue
        if a in SCIENCE_TOKENS or b in SCIENCE_TOKENS:
            phrase_scores[phrase] = phrase_scores.get(phrase, 0.0) + 1.6
        elif a in {"bleeding", "blood"} or b in {"ice", "glacier", "antarctica", "kidney", "nephron", "nephrons"}:
            phrase_scores[phrase] = phrase_scores.get(phrase, 0.0) + 1.2

    if not phrase_scores:
        return []

    ranked = sorted(phrase_scores.items(), key=lambda it: (-it[1], -len(it[0]), it[0]))
    return [phrase for phrase, _score in ranked[: max(1, int(max_phrases))]]


GEOGRAPHIC_KEYWORDS = {
    "blood falls", "antarctica", "namib", "desert", "mcmurdo",
    "grand canyon", "sahara", "amazon", "niagara", "everest",
    "death valley", "yellowstone", "iceland", "maldives", "norway",
    "new zealand", "patagonia", "galapagos", "great barrier reef",
    "thunderstorm", "tornado", "glacier", "iceberg", "polar", "arctic", "aurora",
}


def _is_geographic_query(query: str) -> bool:
    """
    Returns True if the query contains geographic place names or phenomena.
    If True, special search strategies apply (phrase search, exact match boost).
    """
    lower = query.lower()
    for geo_term in GEOGRAPHIC_KEYWORDS:
        if geo_term in lower:
            return True
    return False


def _query_variants(query: str) -> list[str]:
    cleaned = _clean_query_text(query)
    parts = [p for p in cleaned.split() if p]
    if not parts:
        return ["nature vertical"]

    # For geographic queries, prioritize exact phrase + components
    if _is_geographic_query(cleaned):
        variants = [cleaned]
        # Try just the geographic terms
        for part in parts:
            if len(part) >= 5:
                variants.append(part)
        # Try combining geographic terms with descriptive words
        if len(parts) > 1:
            geo_core = " ".join(parts[:min(3, len(parts))])
            variants.insert(0, geo_core)
        return _dedupe(variants)
    
    # Original logic for non-geographic queries
    subject = " ".join(parts[:3])
    action = " ".join(parts[1:4]) if len(parts) >= 4 else " ".join(parts[:2])
    mood = " ".join(parts[-3:]) if len(parts) >= 3 else subject
    variants = [
        subject,
        f"{subject} closeup",
        f"{action} slow motion",
        f"{mood} golden hour",
        f"{subject} vertical",
    ]
    return _dedupe(variants)


@dataclass(frozen=True)
class StockProviderAdapter:
    provider_id: str
    name: str
    cache_subdir: str
    api_key_env: str | None
    fetch_fn: Callable[..., list[Path]]


def _build_provider_adapters() -> list[StockProviderAdapter]:
    """Provider adapter scaffold: register providers in one place."""
    return [
        StockProviderAdapter(
            provider_id="pexels",
            name="Pexels Video",
            cache_subdir="pexels",
            api_key_env="PEXELS_API_KEY",
            fetch_fn=_download_from_pexels,
        ),
        StockProviderAdapter(
            provider_id="pixabay",
            name="Pixabay Video",
            cache_subdir="pixabay",
            api_key_env="PIXABAY_API_KEY",
            fetch_fn=_download_from_pixabay,
        ),
        # New provider: keyless Openverse images for source diversity.
        StockProviderAdapter(
            provider_id="openverse",
            name="Openverse Images",
            cache_subdir="openverse_images",
            api_key_env=None,
            fetch_fn=_download_images_from_openverse,
        ),
        StockProviderAdapter(
            provider_id="pexels",
            name="Pexels Images",
            cache_subdir="pexels_images",
            api_key_env="PEXELS_API_KEY",
            fetch_fn=_download_images_from_pexels,
        ),
        StockProviderAdapter(
            provider_id="pixabay",
            name="Pixabay Images",
            cache_subdir="pixabay_images",
            api_key_env="PIXABAY_API_KEY",
            fetch_fn=_download_images_from_pixabay,
        ),
        StockProviderAdapter(
            provider_id="youtube-cc",
            name="YouTube Creative Commons",
            cache_subdir="youtube_cc",
            api_key_env=None,
            fetch_fn=_download_videos_from_youtube_cc,
        ),
        StockProviderAdapter(
            provider_id="ai-qwen",
            name="AI Generated (Ollama Local)",
            cache_subdir="ai_qwen",
            api_key_env=None,
            fetch_fn=_download_ai_generated_from_ollama_qwen,
        ),
    ]


def _provider_priority_for_plan(plan: list[PlannedSegment]) -> dict[str, int]:
    priority: dict[str, int] = {}
    for segment in plan:
        sources = [str(item).strip().lower() for item in (segment.preferred_sources or []) if str(item).strip()]
        for weight, source in enumerate(sources[::-1], start=1):
            if source not in {"local", "pexels", "pixabay", "openverse", "youtube-cc", "ai-qwen"}:
                continue
            priority[source] = priority.get(source, 0) + weight
    return priority


def fetch_stock_clips(
    plan: list[PlannedSegment],
    output_path: Path,
    width: int,
    height: int,
    keywords_override: str,
    log: callable,
    full_plan_size: int | None = None,
) -> list[Path]:
    provider_adapters = _build_provider_adapters()
    provider_keys: dict[str, str] = {}
    enabled_adapters: list[StockProviderAdapter] = []
    allow_youtube_cc = _setting_enabled(ALLOW_YOUTUBE_CC_STOCK_FETCH_SETTING, default=True)
    ytdlp_cookiefile = _resolve_ytdlp_cookie_file(log)
    for adapter in provider_adapters:
        if adapter.provider_id == "youtube-cc" and not (allow_youtube_cc or ytdlp_cookiefile):
            log(
                "YouTube CC provider skipped: enable ALLOW_YOUTUBE_CC_STOCK_FETCH or set YTDLP_COOKIES_FILE to use it."
            )
            continue
        if not adapter.api_key_env:
            enabled_adapters.append(adapter)
            continue
        key = _validated_api_key(adapter.api_key_env, log)
        provider_keys[adapter.api_key_env] = key
        if key:
            enabled_adapters.append(adapter)

    if not enabled_adapters:
        log("Stock fetch skipped: no provider API keys configured and no keyless providers enabled.")
        return []

    provider_priority = _provider_priority_for_plan(plan)
    enabled_adapters = sorted(
        enabled_adapters,
        key=lambda adapter: (-provider_priority.get(adapter.provider_id, 0), adapter.name.lower()),
    )

    queries = _build_queries(plan, keywords_override)
    target_count = _target_clip_count(
        plan=plan,
        queries=queries,
        keywords_override=keywords_override,
        full_plan_size=full_plan_size,
    )
    # Fetch a small headroom to improve per-scene best-match quality while keeping runtime bounded.
    candidate_target = max(target_count, min(target_count + 4, int(target_count * 1.35)))
    cache_dir = output_path.parent / "_stock_cache"
    downloaded: list[Path] = []
    seen_paths: set[Path] = set()

    if keywords_override.strip():
        log(f"Manual stock hint(s): {keywords_override.strip()}")
    log(
        f"Stock keyword count: {len(queries)} | "
        f"Target clips: {target_count} | candidate pool target: {candidate_target}"
    )
    if queries:
        preview = "; ".join(queries[:4])
        log(f"Stock query preview: {preview}")
    if provider_priority:
        provider_names = ", ".join(adapter.name for adapter in enabled_adapters)
        log(f"Stock provider order: {provider_names}")

    def _run_provider(
        adapter: StockProviderAdapter,
        *,
        provider_queries: list[str],
        provider_target: int,
    ) -> None:
        nonlocal downloaded
        if provider_target <= 0:
            return
        key = provider_keys.get(adapter.api_key_env or "", "") if adapter.api_key_env else ""
        try:
            if adapter.api_key_env:
                downloaded.extend(
                    adapter.fetch_fn(
                        api_key=key,
                        queries=provider_queries,
                        cache_dir=cache_dir / adapter.cache_subdir,
                        width=width,
                        height=height,
                        target_count=provider_target,
                        seen_paths=seen_paths,
                        log=log,
                    )
                )
            else:
                downloaded.extend(
                    adapter.fetch_fn(
                        queries=provider_queries,
                        cache_dir=cache_dir / adapter.cache_subdir,
                        width=width,
                        height=height,
                        target_count=provider_target,
                        seen_paths=seen_paths,
                        log=log,
                    )
                )
        except Exception as exc:
            log(f"Provider '{adapter.name}' failed: {exc}")

    # Phase 1: quick seed from each provider for source diversity with low latency.
    seed_queries = queries[: max(2, min(MAX_PROVIDER_QUERY_SLICE, len(queries)))]
    for adapter in enabled_adapters:
        if len(downloaded) >= candidate_target:
            break
        _run_provider(
            adapter,
            provider_queries=seed_queries,
            provider_target=min(SEED_FETCH_PER_PROVIDER, max(0, candidate_target - len(downloaded))),
        )

    # Phase 2: expand by score potential until candidate pool target is met.
    if len(downloaded) < candidate_target:
        for adapter in enabled_adapters:
            if len(downloaded) >= candidate_target:
                break
            _run_provider(
                adapter,
                provider_queries=queries[: max(2, min(len(queries), MAX_PROVIDER_QUERY_SLICE + 4))],
                provider_target=max(0, candidate_target - len(downloaded)),
            )

    if enabled_adapters:
        provider_names = ", ".join(adapter.name for adapter in enabled_adapters)
        log(f"Enabled stock providers: {provider_names}")

    # Keep pool bounded for downstream matcher runtime.
    return downloaded[:candidate_target]


def _download_videos_from_youtube_cc(
    queries: list[str],
    cache_dir: Path,
    width: int,
    height: int,
    target_count: int,
    seen_paths: set[Path],
    log: callable,
) -> list[Path]:
    del width, height
    try:
        import yt_dlp
    except Exception:
        log("YouTube CC provider skipped: install yt-dlp to enable Creative Commons downloads.")
        return []

    cookiefile = _resolve_ytdlp_cookie_file(log)
    if not cookiefile:
        log(
            "YouTube CC note: unauthenticated requests may be rate-limited by YouTube. "
            f"Set {YTDLP_COOKIES_FILE_SETTING} in env/.env to a Netscape cookies file for better reliability."
        )

    yt_logger = _YtDlpLogProxy(log)
    results: list[Path] = []
    auth_blocked = False
    for query in queries[:6]:
        if len(results) >= target_count or auth_blocked:
            break

        search_term = f"ytsearch5:{query} b roll creative commons no talking no face no people"
        probe_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
            "extract_flat": False,
            "ignoreerrors": True,
            "socket_timeout": 15,
            "logger": yt_logger,
        }
        if cookiefile:
            probe_opts["cookiefile"] = str(cookiefile)
        try:
            with yt_dlp.YoutubeDL(probe_opts) as ydl:
                info = ydl.extract_info(search_term, download=False) or {}
        except Exception as exc:
            log(f"YouTube CC search failed for '{query}': {exc}")
            if _is_youtube_auth_block_error(exc):
                log(
                    "YouTube CC provider paused after an authentication challenge. "
                    f"Export browser cookies and set {YTDLP_COOKIES_FILE_SETTING} to continue YouTube downloads."
                )
                auth_blocked = True
            continue

        if yt_logger.auth_blocked:
            auth_blocked = True
            continue

        entries = info.get("entries") or []
        if not isinstance(entries, list):
            continue

        for entry in entries:
            if len(results) >= target_count:
                break
            if not isinstance(entry, dict):
                continue

            video_id = str(entry.get("id") or "").strip()
            webpage_url = str(entry.get("webpage_url") or entry.get("url") or "").strip()
            license_text = str(entry.get("license") or "").strip().lower()
            title = str(entry.get("title") or "").strip()

            if not video_id or not webpage_url:
                continue

            # Keep this provider restricted to explicit CC metadata when available.
            if license_text and "creative commons" not in license_text and "cc" not in license_text:
                continue

            destination = cache_dir / f"ytcc_{video_id}.mp4"
            if destination in seen_paths:
                continue

            metadata = {
                "provider": "youtube-cc",
                "query": query,
                "title": title,
                "tags": "youtube,creative-commons",
            }
            if _metadata_mentions_excluded_women_terms(metadata):
                continue
            if _metadata_mentions_talking_human_terms(metadata):
                continue
            if _metadata_mentions_face_terms(metadata):
                continue
            if _metadata_mentions_vulgar_terms(metadata):
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and destination.stat().st_size > 0:
                seen_paths.add(destination)
                _write_metadata_sidecar(destination, metadata)
                log(f"Using cached stock clip: {destination.name}")
                results.append(destination)
                continue

            outtmpl = str(destination.with_suffix("")) + ".%(ext)s"
            dl_opts = {
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "format": "bv*[ext=mp4][height<=1080]+ba[ext=m4a]/b[ext=mp4]/best[ext=mp4]/best",
                "outtmpl": outtmpl,
                "merge_output_format": "mp4",
                "ignoreerrors": True,
                "socket_timeout": 20,
                "logger": yt_logger,
            }
            if cookiefile:
                dl_opts["cookiefile"] = str(cookiefile)
            try:
                with yt_dlp.YoutubeDL(dl_opts) as ydl:
                    ydl.download([webpage_url])
            except Exception as exc:
                log(f"YouTube CC download failed for '{title or video_id}': {exc}")
                if _is_youtube_auth_block_error(exc):
                    log(
                        "YouTube CC provider paused after an authentication challenge. "
                        f"Export browser cookies and set {YTDLP_COOKIES_FILE_SETTING} to continue YouTube downloads."
                    )
                    auth_blocked = True
                continue

            if yt_logger.auth_blocked:
                auth_blocked = True
                continue

            produced = destination if destination.exists() else None
            if produced is None:
                candidates = sorted(destination.parent.glob(f"ytcc_{video_id}.*"))
                for candidate in candidates:
                    if candidate.suffix.lower() in {".mp4", ".webm", ".mkv", ".mov"} and candidate.stat().st_size > 0:
                        produced = candidate
                        break

            if produced is None:
                continue

            seen_paths.add(produced)
            _write_metadata_sidecar(produced, metadata)
            log(f"Downloaded stock clip: {produced.name}")
            results.append(produced)
            break

    return results


def _download_ai_generated_from_ollama_qwen(
    queries: list[str],
    cache_dir: Path,
    width: int,
    height: int,
    target_count: int,
    seen_paths: set[Path],
    log: callable,
) -> list[Path]:
    global _OLLAMA_WORKING_MEDIA_MODEL

    if target_count <= 0:
        return []

    results: list[Path] = []
    model = _read_setting(OLLAMA_MEDIA_MODEL_SETTING) or OLLAMA_MEDIA_MODEL_CANDIDATES[0]
    ollama_ok = _is_ollama_media_available(log)
    if not ollama_ok:
        log("AI Generated (Ollama Local): disabled when Ollama is unavailable to avoid non-cinematic fallback clips.")
        return []
    attempted = 0
    mode = _visual_prompt_mode()
    max_queries = _visual_prompt_query_budget(mode)
    for query in queries[: max(1, min(max_queries, len(queries)) )]:
        if len(results) >= target_count:
            break
        attempted += 1

        prompt = _ollama_visual_prompt(query=query, model=model, log=log, allow_ollama=ollama_ok)
        seed_key = f"{query}|{prompt}|{width}x{height}"
        digest = hashlib.sha1(seed_key.encode("utf-8")).hexdigest()[:12]
        destination = cache_dir / f"ai_qwen_{digest}.mp4"
        if destination.name.strip().lower() in DISALLOWED_AI_FILENAMES:
            if destination.exists():
                try:
                    destination.unlink()
                except Exception:
                    pass
            continue
        if destination in seen_paths:
            continue

        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and destination.stat().st_size > 0:
            if destination.name.strip().lower() in DISALLOWED_AI_FILENAMES:
                try:
                    destination.unlink()
                except Exception:
                    pass
                continue
            seen_paths.add(destination)
            _write_metadata_sidecar(
                destination,
                {
                    "provider": "ai-qwen",
                    "query": query,
                    "title": prompt,
                    "tags": f"ai,ollama,{_OLLAMA_WORKING_MEDIA_MODEL or model},generated",
                },
            )
            results.append(destination)
            log(f"Using cached AI generated clip: {destination.name}")
            continue

        generated = _render_ai_motion_clip(
            destination=destination,
            width=width,
            height=height,
            prompt=prompt,
            seed_key=seed_key,
            log=log,
        )
        if generated is None:
            continue
        if generated.name.strip().lower() in DISALLOWED_AI_FILENAMES:
            try:
                generated.unlink()
            except Exception:
                pass
            continue

        seen_paths.add(generated)
        _write_metadata_sidecar(
            generated,
            {
                "provider": "ai-qwen",
                "query": query,
                "title": prompt,
                "tags": f"ai,ollama,{_OLLAMA_WORKING_MEDIA_MODEL or model},generated",
            },
        )
        results.append(generated)
        log(f"Generated AI clip: {generated.name}")

    if attempted and not results:
        log("AI Generated (Ollama Local) provider produced no clips for this run.")
    return results


def _ollama_visual_prompt(query: str, model: str, log: callable, allow_ollama: bool = True) -> str:
    global _OLLAMA_WORKING_MEDIA_MODEL, _OLLAMA_VISUAL_PROMPT_CACHE, _OLLAMA_VISUAL_PROMPT_STATE

    default_prompt = (
        f"cinematic vertical b-roll of {query}, 35mm look, natural light, realistic motion, "
        "shallow depth of field, no abstract patterns, no women, no talking humans, no sexualized content"
    )
    mode = _visual_prompt_mode()
    _reset_visual_prompt_state_if_needed(mode)

    cache_key = f"{mode}|{_clean_query_text(query)}"
    cached = _OLLAMA_VISUAL_PROMPT_CACHE.get(cache_key)
    if cached:
        return cached

    if not allow_ollama or _OLLAMA_VISUAL_PROMPT_STATE.get("disabled"):
        return default_prompt

    candidates: list[str] = []
    for item in _visual_prompt_model_candidates(mode, configured_model=model):
        token = str(item or "").strip()
        if token and token not in candidates:
            candidates.append(token)

    budget = _visual_prompt_budget(mode)
    if int(_OLLAMA_VISUAL_PROMPT_STATE.get("used", 0)) >= budget:
        _OLLAMA_VISUAL_PROMPT_CACHE[cache_key] = default_prompt
        return default_prompt

    for model_name in candidates:
        body = {
            "model": model_name,
            "stream": False,
            "prompt": wrap_ollama_prompt((
                "Write one short visual prompt for a stock b-roll shot. "
                "Return only plain text, no markdown, max 14 words. "
                "Use cinematic realism: camera movement, real-world subjects, natural lighting, filmic composition. "
                "Do not use abstract, rainbow, kaleidoscope, neon, or psychedelic visuals. "
                "Exclude women subjects. "
                "Exclude humans talking to camera, interviews, podcasts, and talking heads. "
                "Exclude sexualized or suggestive content, including lingerie, bikini, bra, nudity, or anime pin-up characters. "
                f"Topic: {query}"
            ), channel="visual"),
            "options": {
                "temperature": _visual_prompt_temperature(mode),
                "num_predict": _visual_prompt_num_predict(mode),
            },
        }

        request = Request(
            "http://localhost:11434/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
        )
        try:
            with urlopen(request, timeout=_visual_prompt_timeout(mode)) as response:
                payload = json.loads(response.read().decode("utf-8"))
            raw = str(payload.get("response") or "").strip()
            cleaned = " ".join(raw.split())
            if cleaned:
                _OLLAMA_WORKING_MEDIA_MODEL = model_name
                _OLLAMA_VISUAL_PROMPT_STATE["used"] = int(_OLLAMA_VISUAL_PROMPT_STATE.get("used", 0)) + 1
                _OLLAMA_VISUAL_PROMPT_CACHE[cache_key] = cleaned[:180]
                return cleaned[:180]
        except Exception as exc:
            log(f"Ollama visual prompt model '{model_name}' failed for '{query}': {exc}")
            continue

    _OLLAMA_VISUAL_PROMPT_STATE["misses"] = int(_OLLAMA_VISUAL_PROMPT_STATE.get("misses", 0)) + 1
    if int(_OLLAMA_VISUAL_PROMPT_STATE.get("misses", 0)) >= max(2, budget):
        _OLLAMA_VISUAL_PROMPT_STATE["disabled"] = True
        if allow_ollama:
            log(
                "Ollama visual prompt downgraded for this run after repeated misses; using fast fallback prompts."
            )
    _OLLAMA_VISUAL_PROMPT_CACHE[cache_key] = default_prompt
    return default_prompt


def _visual_prompt_mode() -> str:
    raw = _read_setting(OLLAMA_VISUAL_PROMPT_MODE_SETTING) or "fast-smart"
    mode = raw.strip().lower().replace("_", "-")
    if mode in {"off", "disabled", "none"}:
        return "disabled"
    if mode in {"fast", "fast-smart", "balanced", "quality"}:
        return "fast-smart" if mode == "fast" else mode
    return "fast-smart"


def _reset_visual_prompt_state_if_needed(mode: str) -> None:
    current = str(_OLLAMA_VISUAL_PROMPT_STATE.get("mode") or "")
    if current == mode:
        return
    _OLLAMA_VISUAL_PROMPT_STATE["mode"] = mode
    _OLLAMA_VISUAL_PROMPT_STATE["used"] = 0
    _OLLAMA_VISUAL_PROMPT_STATE["misses"] = 0
    _OLLAMA_VISUAL_PROMPT_STATE["disabled"] = False
    _OLLAMA_VISUAL_PROMPT_CACHE.clear()


def _visual_prompt_budget(mode: str) -> int:
    if mode == "quality":
        return 6
    if mode == "balanced":
        return 4
    if mode == "disabled":
        return 0
    return 2


def _visual_prompt_query_budget(mode: str) -> int:
    if mode == "quality":
        return 6
    if mode == "balanced":
        return 4
    return 2


def _visual_prompt_timeout(mode: str) -> float:
    if mode == "quality":
        return float(os.getenv("OLLAMA_VISUAL_PROMPT_TIMEOUT_SEC", "3.5") or "3.5")
    if mode == "balanced":
        return float(os.getenv("OLLAMA_VISUAL_PROMPT_TIMEOUT_SEC", "2.0") or "2.0")
    return float(os.getenv("OLLAMA_VISUAL_PROMPT_TIMEOUT_SEC", "1.2") or "1.2")


def _visual_prompt_num_predict(mode: str) -> int:
    if mode == "quality":
        return 48
    if mode == "balanced":
        return 28
    return 20


def _visual_prompt_temperature(mode: str) -> float:
    if mode == "quality":
        return 0.55
    if mode == "balanced":
        return 0.35
    return 0.25


def _visual_prompt_model_candidates(mode: str, configured_model: str) -> list[str]:
    configured = str(configured_model or "").strip()
    if mode == "quality":
        base = [configured, *OLLAMA_MEDIA_MODEL_CANDIDATES]
    elif mode == "balanced":
        base = [configured, "qwen3:latest"]
    else:
        base = [configured, "qwen3:latest"]
    ordered: list[str] = []
    for item in base:
        token = str(item or "").strip()
        if token and token not in ordered:
            ordered.append(token)
    return ordered


def _is_ollama_media_available(log: callable) -> bool:
    global _OLLAMA_MEDIA_AVAILABLE
    if _OLLAMA_MEDIA_AVAILABLE is not None:
        return bool(_OLLAMA_MEDIA_AVAILABLE)

    request = Request(
        "http://localhost:11434/api/tags",
        headers={"User-Agent": USER_AGENT},
    )
    try:
        with urlopen(request, timeout=1.2) as response:
            ok = int(getattr(response, "status", 200)) == 200
            _OLLAMA_MEDIA_AVAILABLE = bool(ok)
    except Exception:
        _OLLAMA_MEDIA_AVAILABLE = False

    if not _OLLAMA_MEDIA_AVAILABLE:
        log("AI Generated (Ollama Local): local Ollama unavailable; using fast fallback prompts.")
    return bool(_OLLAMA_MEDIA_AVAILABLE)


def _render_ai_motion_clip(
    destination: Path,
    width: int,
    height: int,
    prompt: str,
    seed_key: str,
    log: callable,
) -> Path | None:
    try:
        import numpy as np
        try:
            from moviepy import VideoClip
        except Exception:
            from moviepy.editor import VideoClip
    except Exception as exc:
        log(f"AI generated clip skipped (moviepy/numpy unavailable): {exc}")
        return None

    w = max(320, int(width))
    h = max(240, int(height))
    seed = int(hashlib.sha1(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    duration = 2.4 + (seed % 80) / 100.0
    phase_r = ((seed >> 2) & 255) / 255.0
    phase_g = ((seed >> 10) & 255) / 255.0
    phase_b = ((seed >> 18) & 255) / 255.0
    freq_x = 1.2 + ((seed >> 6) & 15) / 10.0
    freq_y = 0.8 + ((seed >> 12) & 15) / 10.0
    speed = 0.35 + ((seed >> 20) & 15) / 30.0

    x = np.linspace(0.0, 1.0, w, dtype=np.float32)
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    def make_frame(t: float):
        tt = float(t)
        r = 0.5 + 0.5 * np.sin((xx * freq_x + yy * 0.3 + tt * speed + phase_r) * 6.28318)
        g = 0.5 + 0.5 * np.sin((xx * 0.6 + yy * freq_y + tt * (speed * 0.8) + phase_g) * 6.28318)
        b = 0.5 + 0.5 * np.sin((xx * 0.25 + yy * 1.1 + tt * (speed * 1.2) + phase_b) * 6.28318)
        arr = np.stack([r, g, b], axis=2)
        arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        return arr

    clip = None
    try:
        clip = VideoClip(make_frame=make_frame, duration=float(duration))
        clip.write_videofile(
            str(destination),
            fps=24,
            codec="libx264",
            audio=False,
            preset="veryfast",
            logger=None,
        )
        if destination.exists() and destination.stat().st_size > 0:
            return destination
        return None
    except Exception as exc:
        log(f"AI clip render failed for '{prompt[:64]}': {exc}")
        return None
    finally:
        if clip is not None:
            try:
                clip.close()
            except Exception:
                pass


def _build_queries(plan: list[PlannedSegment], keywords_override: str) -> list[str]:
    manual_terms = [
        part.strip()
        for part in re.split(r"[,\n]+", keywords_override)
        if part.strip()
    ]

    derived: list[str] = []
    transcript_focus = _extract_transcript_focus_phrases(plan, max_phrases=6)
    for phrase in transcript_focus:
        derived.append(phrase)
        derived.extend(_query_variants(phrase)[:2])

    for segment in plan[:20]:
        anchor_terms = [str(item).strip() for item in (segment.anchor_terms or []) if str(item).strip()]
        if anchor_terms:
            anchor_seed = _clean_query_text(" ".join(anchor_terms))
            if anchor_seed:
                derived.append(anchor_seed)
                derived.extend(_query_variants(anchor_seed)[:2])
        seg_seed = _clean_query_text(" ".join([segment.visual_query or "", segment.text or ""]))
        if seg_seed:
            derived.append(seg_seed)
        if segment.visual_query.strip():
            for variant in _query_variants(segment.visual_query.strip())[:3]:
                derived.append(variant)

    plan_text = " ".join((seg.text or "") for seg in plan).lower()
    plan_tokens = re.findall(r"[a-zA-Z']+", plan_text)
    science_hits = sum(1 for tok in plan_tokens if tok in SCIENCE_TOKENS)

    science_queries: list[str] = []
    if science_hits >= 3:
        science_queries.extend(SCIENCE_QUERY_TEMPLATES)

    base_queries = _dedupe(derived + science_queries + DEFAULT_QUERIES)[:36]

    if not manual_terms:
        return base_queries

    manual_phrase = _clean_query_text(" ".join(manual_terms))
    blended: list[str] = []
    for query in base_queries[:14]:
        blended.append(f"{manual_phrase} {query}".strip())

    # Keep some pure AI queries too so user hints guide search without collapsing diversity.
    blended.extend(base_queries[:12])
    blended.extend(_query_variants(manual_phrase))
    return _dedupe(blended)[:42]


def _download_from_pexels(
    api_key: str,
    queries: list[str],
    cache_dir: Path,
    width: int,
    height: int,
    target_count: int,
    seen_paths: set[Path],
    log: callable,
) -> list[Path]:
    results: list[Path] = []
    for query in queries:
        if len(results) >= target_count:
            log(f"Pexels download target reached ({target_count}). Stopping further keyword searches.")
            break
        search_query = f"{query} no people no face no portrait no headshot no child no talking".strip()
        log(f"Searching Pexels for: {search_query}")
        params = urlencode({"query": search_query, "per_page": max(15, MAX_RESULTS_PER_KEYWORD), "orientation": "portrait"})
        request = Request(
            f"https://api.pexels.com/videos/search?{params}",
            headers={"Authorization": api_key, "User-Agent": USER_AGENT},
        )
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            log(f"Pexels request failed for '{query}': {exc}")
            continue

        found = payload.get("videos", [])
        log(f"Pexels results for '{query}': {len(found)}")

        downloaded_for_query = 0
        for video in found:
            if len(results) >= target_count:
                break
            if downloaded_for_query >= MAX_DOWNLOADS_PER_KEYWORD:
                break
            video_url = _select_pexels_video_url(video, width, height)
            if not video_url:
                continue
            destination = cache_dir / f"pexels_{video['id']}.mp4"
            metadata = {
                "provider": "pexels",
                "query": query,
                "title": str(video.get("url") or ""),
                "tags": "",
            }
            clip_path = _download_video(video_url, destination, seen_paths, log, metadata)
            if clip_path is not None:
                results.append(clip_path)
                downloaded_for_query += 1
    return results


def _download_from_pixabay(
    api_key: str,
    queries: list[str],
    cache_dir: Path,
    width: int,
    height: int,
    target_count: int,
    seen_paths: set[Path],
    log: callable,
) -> list[Path]:
    results: list[Path] = []
    for query in queries:
        if len(results) >= target_count:
            log(f"Pixabay download target reached ({target_count}). Stopping further keyword searches.")
            break
        search_query = f"{query} no people no face no portrait no headshot no child no talking".strip()
        log(f"Searching Pixabay for: {search_query}")
        params = urlencode({"key": api_key, "q": search_query, "per_page": max(15, MAX_RESULTS_PER_KEYWORD), "orientation": "vertical"})
        request = Request(
            f"https://pixabay.com/api/videos/?{params}",
            headers={"User-Agent": USER_AGENT},
        )
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            log(f"Pixabay request failed for '{query}': {exc}")
            continue

        found = payload.get("hits", [])
        log(f"Pixabay results for '{query}': {len(found)}")

        downloaded_for_query = 0
        for video in found:
            if len(results) >= target_count:
                break
            if downloaded_for_query >= MAX_DOWNLOADS_PER_KEYWORD:
                break
            video_url = _select_pixabay_video_url(video, width, height)
            if not video_url:
                continue
            destination = cache_dir / f"pixabay_{video['id']}.mp4"
            metadata = {
                "provider": "pixabay",
                "query": query,
                "title": str(video.get("pageURL") or ""),
                "tags": str(video.get("tags") or ""),
            }
            clip_path = _download_video(video_url, destination, seen_paths, log, metadata)
            if clip_path is not None:
                results.append(clip_path)
                downloaded_for_query += 1
    return results


def _download_images_from_pexels(
    api_key: str,
    queries: list[str],
    cache_dir: Path,
    width: int,
    height: int,
    target_count: int,
    seen_paths: set[Path],
    log: callable,
) -> list[Path]:
    del width, height
    results: list[Path] = []
    for query in queries:
        if len(results) >= target_count:
            break
        search_query = f"{query} no people no face no portrait no headshot no child no talking".strip()
        params = urlencode({"query": search_query, "per_page": 3, "orientation": "portrait"})
        request = Request(
            f"https://api.pexels.com/v1/search?{params}",
            headers={"Authorization": api_key, "User-Agent": USER_AGENT},
        )
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:
            continue

        for photo in payload.get("photos", []):
            if len(results) >= target_count:
                break
            image_url = str(((photo.get("src") or {}).get("large2x") or (photo.get("src") or {}).get("portrait") or "")).strip()
            if not image_url:
                continue
            destination = cache_dir / f"pexels_photo_{photo['id']}.jpg"
            metadata = {
                "provider": "pexels-image",
                "query": query,
                "title": str(photo.get("url") or ""),
                "tags": str(photo.get("alt") or ""),
            }
            clip_path = _download_binary(image_url, destination, seen_paths, log, metadata, asset_label="stock image")
            if clip_path is not None:
                results.append(clip_path)
                break
    return results


def _download_images_from_pixabay(
    api_key: str,
    queries: list[str],
    cache_dir: Path,
    width: int,
    height: int,
    target_count: int,
    seen_paths: set[Path],
    log: callable,
) -> list[Path]:
    del width, height
    results: list[Path] = []
    for query in queries:
        if len(results) >= target_count:
            break
        params = urlencode({"key": api_key, "q": query, "per_page": 3, "image_type": "photo", "orientation": "vertical"})
        request = Request(
            f"https://pixabay.com/api/?{params}",
            headers={"User-Agent": USER_AGENT},
        )
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:
            continue

        for photo in payload.get("hits", []):
            if len(results) >= target_count:
                break
            image_url = str(photo.get("largeImageURL") or photo.get("webformatURL") or "").strip()
            if not image_url:
                continue
            destination = cache_dir / f"pixabay_photo_{photo['id']}.jpg"
            metadata = {
                "provider": "pixabay-image",
                "query": query,
                "title": str(photo.get("pageURL") or ""),
                "tags": str(photo.get("tags") or ""),
            }
            clip_path = _download_binary(image_url, destination, seen_paths, log, metadata, asset_label="stock image")
            if clip_path is not None:
                results.append(clip_path)
                break
    return results


def _download_images_from_openverse(
    queries: list[str],
    cache_dir: Path,
    width: int,
    height: int,
    target_count: int,
    seen_paths: set[Path],
    log: callable,
) -> list[Path]:
    del width, height
    results: list[Path] = []
    for query in queries:
        if len(results) >= target_count:
            break

        search_query = query.strip()

        params = urlencode(
            {
                "q": search_query,
                "page_size": 4,
                "license_type": "commercial",
                "extension": "jpg,png,webp",
            }
        )
        request = Request(
            f"https://api.openverse.org/v1/images/?{params}",
            headers={"User-Agent": USER_AGENT},
        )
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            log(f"Openverse request failed for '{query}': {exc}")
            continue

        found = payload.get("results", [])
        if isinstance(found, list):
            log(f"Openverse image results for '{query}': {len(found)}")
        else:
            continue

        for photo in found:
            if len(results) >= target_count:
                break
            if not isinstance(photo, dict):
                continue

            image_url = str(
                photo.get("url")
                or photo.get("thumbnail")
                or photo.get("source")
                or ""
            ).strip()
            if not image_url:
                continue

            photo_id = str(photo.get("id") or "").strip() or hashlib.md5(image_url.encode("utf-8")).hexdigest()[:12]
            destination = cache_dir / f"openverse_{photo_id}.jpg"
            metadata = {
                "provider": "openverse-image",
                "query": query,
                "title": str(photo.get("title") or photo.get("source") or ""),
                "tags": ",".join(str(t) for t in (photo.get("tags") or [])[:8]),
            }
            clip_path = _download_binary(image_url, destination, seen_paths, log, metadata, asset_label="stock image")
            if clip_path is not None:
                results.append(clip_path)
                break

    return results


def _select_pexels_video_url(video: dict, width: int, height: int) -> str | None:
    video_files = video.get("video_files", [])
    best_url = None
    best_score = None
    for item in video_files:
        link = item.get("link")
        if not link or item.get("file_type") != "video/mp4":
            continue
        file_width = int(item.get("width") or 0)
        file_height = int(item.get("height") or 0)
        score = _resolution_score(file_width, file_height, width, height)
        if best_score is None or score > best_score:
            best_score = score
            best_url = link
    return best_url


def _select_pixabay_video_url(video: dict, width: int, height: int) -> str | None:
    variants = video.get("videos", {})
    best_url = None
    best_score = None
    for key in ("large", "medium", "small", "tiny"):
        item = variants.get(key)
        if not item:
            continue
        link = item.get("url")
        if not link:
            continue
        file_width = int(item.get("width") or 0)
        file_height = int(item.get("height") or 0)
        score = _resolution_score(file_width, file_height, width, height)
        if best_score is None or score > best_score:
            best_score = score
            best_url = link
    return best_url


def _resolution_score(file_width: int, file_height: int, target_width: int, target_height: int) -> int:
    fit_bonus = 1_000_000 if file_width >= target_width and file_height >= target_height else 0
    return fit_bonus + (file_width * file_height)


def _download_video(
    url: str,
    destination: Path,
    seen_paths: set[Path],
    log: callable,
    metadata: dict,
) -> Path | None:
    return _download_binary(url, destination, seen_paths, log, metadata, asset_label="stock clip")


def _download_binary(
    url: str,
    destination: Path,
    seen_paths: set[Path],
    log: callable,
    metadata: dict,
    asset_label: str,
) -> Path | None:
    if _metadata_mentions_excluded_women_terms(metadata):
        return None
    if _metadata_mentions_talking_human_terms(metadata):
        return None
    if _metadata_mentions_face_terms(metadata):
        return None
    if _metadata_mentions_vulgar_terms(metadata):
        return None

    if destination in seen_paths:
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen_paths.add(destination)

    if destination.exists() and destination.stat().st_size > 0:
        _write_metadata_sidecar(destination, metadata)
        log(f"Using cached {asset_label}: {destination.name}")
        return destination

    temp_path = destination.with_suffix(destination.suffix + ".part")
    request = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=60) as response, temp_path.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        temp_path.replace(destination)
        _write_metadata_sidecar(destination, metadata)
        log(f"Downloaded {asset_label}: {destination.name}")
        return destination
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        log(f"{asset_label.capitalize()} download failed for {destination.name}: {exc}")
        return None


def _write_metadata_sidecar(destination: Path, metadata: dict) -> None:
    sidecar = destination.with_suffix(destination.suffix + ".json")
    payload = {
        "provider": str(metadata.get("provider") or ""),
        "query": str(metadata.get("query") or ""),
        "title": str(metadata.get("title") or ""),
        "tags": str(metadata.get("tags") or ""),
    }
    sidecar.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def _resolve_ytdlp_cookie_file(log: callable) -> Path | None:
    raw_cookiefile = _read_setting(YTDLP_COOKIES_FILE_SETTING)
    if not raw_cookiefile:
        return None

    candidate = Path(raw_cookiefile).expanduser()
    if not candidate.is_absolute():
        candidate = (Path.cwd() / candidate).resolve()

    if not candidate.exists() or not candidate.is_file():
        log(
            f"Ignoring {YTDLP_COOKIES_FILE_SETTING}: file not found at '{candidate}'."
        )
        return None

    return candidate


class _YtDlpLogProxy:
    def __init__(self, log: callable):
        self._log = log
        self.auth_blocked = False
        self._auth_notice_sent = False

    def debug(self, _msg: str) -> None:
        return

    def warning(self, _msg: str) -> None:
        return

    def error(self, msg: str) -> None:
        if _is_youtube_auth_block_text(msg):
            self.auth_blocked = True
            if not self._auth_notice_sent:
                self._log(
                    "YouTube CC provider paused after an authentication challenge. "
                    f"Export browser cookies and set {YTDLP_COOKIES_FILE_SETTING} to continue YouTube downloads."
                )
                self._auth_notice_sent = True
            return
        self._log(f"YouTube CC provider warning: {msg}")


def _is_youtube_auth_block_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return _is_youtube_auth_block_text(message)


def _is_youtube_auth_block_text(message: str) -> bool:
    message = str(message).lower()
    indicators = (
        "sign in to confirm",
        "not a bot",
        "use --cookies-from-browser",
        "use --cookies",
        "authentication",
    )
    return any(token in message for token in indicators)


def _read_setting(name: str) -> str:
    direct_value = os.getenv(name, "").strip()
    if direct_value:
        return direct_value

    for candidate in _env_file_candidates():
        if not candidate.exists():
            continue
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == name:
                return value.strip().strip('"').strip("'")
    return ""


def _setting_enabled(name: str, default: bool = False) -> bool:
    raw = _read_setting(name).strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "y", "on"}


def _validated_api_key(name: str, log: callable) -> str:
    value = _read_setting(name)
    lowered = value.lower()
    if lowered.startswith("http://") or lowered.startswith("https://"):
        log(f"Ignoring {name}: value looks like a URL, not an API key.")
        return ""
    return value


def _env_file_candidates() -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()

    search_roots = [Path.cwd(), Path(__file__).resolve().parent]
    for root in search_roots:
        current = root.resolve()
        for directory in (current, *current.parents):
            candidate = directory / ".env"
            if candidate in seen:
                continue
            seen.add(candidate)
            candidates.append(candidate)

    return candidates


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def _target_clip_count(
    plan: list[PlannedSegment],
    queries: list[str],
    keywords_override: str,
    full_plan_size: int | None = None,
) -> int:
    del keywords_override
    effective_plan_size = max(int(full_plan_size or 0), len(plan))
    min_target = max(4, min(10, max(6, int(effective_plan_size * 0.35))))
    if queries:
        # Keep download volume tied to scene count, not just manual keyword count.
        keyword_scaled_target = max(len(plan), min(8, len(plan) + 2), min_target)
        hard_cap = max(8, MAX_DOWNLOADS_PER_KEYWORD * len(queries))
        return min(max(len(plan), keyword_scaled_target, min_target), hard_cap)
    return min(max(min_target, len(plan)), 12)