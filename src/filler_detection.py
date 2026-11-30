"""Filler-word detection for AI Video Studio (Phase 5.1).

Reads local transcript data (using word-level timestamps when they are
available and reliable) and produces reviewable edit recommendations for
verbal fillers such as "um", "uh", "you know", or "like".

IMPORTANT: This module performs ANALYSIS ONLY. It never modifies the source
media, the transcript, the EDL, or the database, and it adds no external
dependencies and makes no network/API calls.

Design goals
------------
- Deterministic: identical input always yields identical recommendations
  (stable ordering and deterministic IDs).
- Conservative: context-dependent words ("like", "actually", "basically",
  "you know", "i mean", "hmm") are only ever flagged for review
  (``review_worthy`` / ``uncertain``); they are never auto-classified as
  removable. Only unambiguous fillers ("um", "uh", "er") with reliable
  timestamps become removal candidates (``potentially_removable``).
- Safe with bad data: missing, malformed, or unreliable timestamps degrade a
  detection to a low-confidence ``uncertain`` recommendation (never a removal
  candidate) instead of raising or guessing.
- Non-destructive: the original transcript object is never mutated.
"""

import logging
import math
import re
from typing import Any

from editing_intelligence import (
    Recommendation,
    compute_recommendation_id,
    get_transcript_context,
    validate_transcript,
)

logger = logging.getLogger(__name__)

# Recommendation type emitted by this module.
FILLER_RECOMMENDATION_TYPE = "filler_word"

# Unambiguous fillers: almost always safe to remove when isolated.
_ALWAYS_FILLERS = frozenset({"um", "uh", "er"})

# Context-dependent fillers: always flagged for review, never auto-removable.
_CONTEXT_FILLERS = frozenset({"hmm", "basically", "actually", "like"})

# Multi-word context-dependent phrases, matched over consecutive tokens.
_CONTEXT_PHRASES = (
    ("you", "know"),
    ("i", "mean"),
)

# Matches word tokens on letter/apostrophe boundaries so that partial words
# ("alike", "hummus", "her") never match a filler.
_TOKEN_RE = re.compile(r"[a-z']+")

# A subject pronoun immediately before "like" signals the verb usage
# ("I like it") rather than the discourse-marker filler.
_SUBJECT_PRONOUNS = frozenset({"i", "you", "we", "they", "he", "she", "it"})

# Objects that make "i mean" a meaningful verb phrase ("I mean it").
_MEANINGFUL_I_MEAN_OBJECTS = frozenset(
    {"it", "that", "this", "what", "everything", "something"}
)

# Default cap on the number of filler recommendations emitted per analysis.
_DEFAULT_MAX_DETECTIONS = 200


def _safe_float(value: Any) -> float | None:
    """Return *value* as a finite float, or None if it cannot be converted."""
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _tokenize_segment(segment: dict) -> list[dict]:
    """Return ordered tokens for a transcript segment.

    Each token is a dict with ``norm`` (lowercase letters/apostrophes),
    ``start``, ``end``, and ``reliable`` (whether the timestamps are usable).
    Word-level timestamps are preferred; when they are absent or malformed the
    segment's own text/timestamps are used and marked unreliable.
    """
    tokens: list[dict] = []
    words = segment.get("words") or []

    if isinstance(words, list):
        for word in words:
            if not isinstance(word, dict):
                continue
            raw = str(word.get("word", ""))
            start = _safe_float(word.get("start"))
            end = _safe_float(word.get("end"))
            reliable = start is not None and end is not None and end >= start
            for piece in _TOKEN_RE.findall(raw.lower()):
                tokens.append(
                    {"norm": piece, "start": start, "end": end, "reliable": reliable}
                )

    if not tokens:
        # Fall back to segment-level text with unreliable timestamps.
        seg_start = _safe_float(segment.get("start"))
        seg_end = _safe_float(segment.get("end"))
        text = str(segment.get("text", ""))
        for piece in _TOKEN_RE.findall(text.lower()):
            tokens.append(
                {"norm": piece, "start": seg_start, "end": seg_end, "reliable": False}
            )

    return tokens


def _is_meaningful_use(norm: str, prev: str | None, nxt: str | None) -> bool:
    """Return True when a context-dependent word is a meaningful (non-filler) use."""
    if norm == "like":
        if prev in _SUBJECT_PRONOUNS:
            return True
        if nxt == "to":
            return True
    elif norm == "you know":
        if prev == "do":
            return True
    elif norm == "i mean":
        if nxt in _MEANINGFUL_I_MEAN_OBJECTS:
            return True
    return False


def _match_span(tokens: list[dict], start_index: int, length: int) -> dict:
    """Build a match descriptor for *length* tokens starting at *start_index*."""
    first = tokens[start_index]
    last = tokens[start_index + length - 1]
    reliable = all(tokens[i]["reliable"] for i in range(start_index, start_index + length))
    if reliable:
        start = first["start"]
        end = last["end"]
    else:
        start = None
        end = None
    matched_text = " ".join(tokens[i]["norm"] for i in range(start_index, start_index + length))
    prev = tokens[start_index - 1]["norm"] if start_index > 0 else None
    after_index = start_index + length
    nxt = tokens[after_index]["norm"] if after_index < len(tokens) else None
    return {
        "norm": matched_text,
        "length": length,
        "reliable": reliable,
        "start": start,
        "end": end,
        "prev": prev,
        "next": nxt,
    }


def _scan_tokens(tokens: list[dict]) -> list[dict]:
    """Scan tokens for filler matches (deterministic, left-to-right)."""
    matches: list[dict] = []
    i = 0
    n = len(tokens)
    while i < n:
        # Multi-word phrases take precedence over single tokens.
        if i + 1 < n:
            pair = (tokens[i]["norm"], tokens[i + 1]["norm"])
            if pair in _CONTEXT_PHRASES:
                match = _match_span(tokens, i, 2)
                if not _is_meaningful_use(match["norm"], match["prev"], match["next"]):
                    match["kind"] = "context"
                    matches.append(match)
                i += 2
                continue

        norm = tokens[i]["norm"]
        if norm in _ALWAYS_FILLERS:
            match = _match_span(tokens, i, 1)
            match["kind"] = "always"
            matches.append(match)
            i += 1
            continue

        if norm in _CONTEXT_FILLERS:
            match = _match_span(tokens, i, 1)
            if not _is_meaningful_use(norm, match["prev"], match["next"]):
                match["kind"] = "context"
                matches.append(match)
            i += 1
            continue

        i += 1

    return matches


def _classify(match: dict) -> tuple[str, float, str, str]:
    """Return (classification, confidence, risk, uncertainty) for a match."""
    reliable = match["reliable"]
    if match["kind"] == "always":
        if reliable:
            return (
                "potentially_removable",
                0.9,
                "Low - unambiguous filler word",
                "None - clear filler",
            )
        return (
            "uncertain",
            0.35,
            "High - timestamps unreliable; verify before cutting",
            "Word-level timestamps missing or invalid; using segment-level estimate",
        )

    # Context-dependent filler: conservative, review only.
    if reliable:
        return (
            "review_worthy",
            0.5,
            "Medium - context-dependent; may be meaningful",
            "Context-dependent usage; confirm it is not meaningful before removal",
        )
    return (
        "uncertain",
        0.3,
        "High - timestamps unreliable; verify before cutting",
        "Word-level timestamps missing or invalid; context-dependent word",
    )


def _build_recommendation(
    match: dict,
    segment: dict,
    segments: list[dict],
    job_id: str | None,
) -> Recommendation | None:
    """Convert a match into a Recommendation, or None if it cannot be placed."""
    classification, confidence, risk, uncertainty = _classify(match)

    if match["reliable"]:
        start = match["start"]
        end = match["end"]
        timestamp_note = ""
    else:
        start = _safe_float(segment.get("start"))
        end = _safe_float(segment.get("end"))
        timestamp_note = " (no reliable word timestamps)"

    if start is None or end is None or end < start or start < 0:
        # Cannot place this detection safely; skip it.
        return None

    duration = round(end - start, 6)
    matched_text = match["norm"]
    if match["kind"] == "always":
        reason = f"Unambiguous filler word '{matched_text}' detected{timestamp_note}"
    else:
        reason = f"Context-dependent filler '{matched_text}' flagged for review{timestamp_note}"

    rec_id = compute_recommendation_id(job_id, start, end, classification)

    return Recommendation(
        id=rec_id,
        type=FILLER_RECOMMENDATION_TYPE,
        classification=classification,
        start=start,
        end=end,
        duration=duration,
        confidence=round(confidence, 2),
        reason=reason,
        transcript_context_before=get_transcript_context(segments, start, before=True),
        transcript_context_after=get_transcript_context(segments, end, before=False),
        risk=risk,
        uncertainty=uncertainty,
        review_status="pending",
    )


def detect_filler_recommendations(
    transcript: dict | None,
    job_id: str | None = None,
    settings: dict | None = None,
) -> list[Recommendation]:
    """Detect filler words in *transcript* and return reviewable recommendations.

    Args:
        transcript: Transcript dict from the transcription module.
        job_id: Optional job ID for deterministic recommendation IDs.
        settings: Optional settings dict. Supports
            ``settings["editing_intelligence"]["filler_detection"]["enabled"]``
            (default True) and ``...["max_detections"]`` (default 200).

    Returns:
        A deterministically ordered list of Recommendation objects. Empty when
        the transcript is missing/invalid or detection is disabled.
    """
    valid, error = validate_transcript(transcript)
    if not valid:
        logger.info("Filler detection skipped: invalid transcript (%s)", error)
        return []

    filler_cfg: dict = {}
    if settings:
        filler_cfg = (
            settings.get("editing_intelligence", {}).get("filler_detection", {}) or {}
        )
    if not filler_cfg.get("enabled", True):
        return []

    try:
        max_detections = int(filler_cfg.get("max_detections", _DEFAULT_MAX_DETECTIONS))
    except (ValueError, TypeError):
        max_detections = _DEFAULT_MAX_DETECTIONS

    segments = transcript.get("segments", []) or []
    recommendations: list[Recommendation] = []

    for segment in segments:
        if not isinstance(segment, dict):
            continue
        tokens = _tokenize_segment(segment)
        if not tokens:
            continue
        for match in _scan_tokens(tokens):
            rec = _build_recommendation(match, segment, segments, job_id)
            if rec is not None:
                recommendations.append(rec)

    # Deterministic order: by start, then end, then id.
    recommendations.sort(key=lambda r: (r.start, r.end, r.id))

    if max_detections >= 0 and len(recommendations) > max_detections:
        logger.info(
            "Limiting filler recommendations from %d to %d",
            len(recommendations), max_detections,
        )
        recommendations = recommendations[:max_detections]

    return recommendations