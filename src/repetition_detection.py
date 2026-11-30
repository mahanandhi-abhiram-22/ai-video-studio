"""Repetition and self-correction detection for AI Video Studio (Phase 5.2).

Reads local transcript data (using word-level timestamps when they are
available and reliable) and produces reviewable edit recommendations for
unnecessary speech repetitions and obvious verbal self-corrections, e.g.:

    "I, I think this is correct."
    "We need to, we need to do this."
    "Monday, no, Tuesday."

IMPORTANT: This module performs ANALYSIS ONLY. It never modifies the source
media, the transcript, the EDL, or the database, and it adds no external
dependencies and makes no network/API calls.

Design goals
------------
- Deterministic: identical input always yields identical recommendations
  (stable ordering and deterministic IDs).
- Conservative: meaningful repetition, emphasis, and stuttering are NOT treated
  as editing mistakes. Ambiguous repetitions are only ever ``review_worthy`` /
  ``uncertain``. ``potentially_removable`` is reserved for highly reliable,
  clearly redundant immediate function-word repeats with adequate timestamps.
- Safe with bad data: missing, malformed, or unreliable timestamps degrade a
  detection to a low-confidence ``uncertain`` recommendation (never a removal
  candidate) instead of raising or guessing.
- Non-destructive: the original transcript object is never mutated.
"""

import logging
from typing import Any

from editing_intelligence import (
    Recommendation,
    compute_recommendation_id,
    get_transcript_context,
    validate_transcript,
)
from filler_detection import _safe_float, _tokenize_segment

logger = logging.getLogger(__name__)

# Recommendation type emitted by this module.
REPETITION_RECOMMENDATION_TYPE = "repetition"

# Immediate repeats of these words are grammatically meaningful and must NOT be
# flagged ("I know that that is true", "he had had enough").
_MEANINGFUL_REPEATS = frozenset({"that", "had"})

# Immediate repeats of these function words are clearly redundant when isolated
# and (with reliable timestamps) may be treated as removal candidates.
_CLEARLY_REDUNDANT_WORDS = frozenset({
    # Articles
    "the", "a", "an",
    # Subject/object pronouns and possessives
    "i", "you", "we", "they", "he", "she", "it",
    "me", "us", "them", "him", "her",
    "my", "your", "our", "their", "his", "its",
    # Conjunctions
    "and", "but", "or", "nor", "so", "yet",
    # Common auxiliaries (excluding "had", which is meaningful as "had had")
    "is", "was", "were", "am", "are",
    "do", "does", "did", "have", "has",
})

# Discourse markers that introduce an explicit self-correction ("Monday, no,
# Tuesday"). The abandoned word plus the marker is the redundant span.
_CORRECTION_MARKERS = frozenset({"no", "nope", "wait"})

# Repeated phrase lengths (in tokens) considered "short" enough to be reliable.
_PHRASE_LENGTHS = (3, 2)

# Default cap on the number of repetition recommendations emitted per analysis.
_DEFAULT_MAX_DETECTIONS = 200


def _span_norms(tokens: list[dict], start: int, length: int) -> list[str]:
    """Return the normalized tokens for *length* tokens starting at *start*."""
    return [tokens[i]["norm"] for i in range(start, start + length)]


def _span_reliable(tokens: list[dict], start: int, length: int) -> bool:
    """Return True only if every token in the span has reliable timestamps."""
    return all(tokens[i]["reliable"] for i in range(start, start + length))


def _scan_tokens(tokens: list[dict]) -> list[dict]:
    """Scan tokens for repetition / self-correction matches (deterministic)."""
    matches: list[dict] = []
    i = 0
    n = len(tokens)

    while i < n:
        # 1) Explicit self-correction: "X <marker> Y" with X != Y.
        if (
            i + 2 < n
            and tokens[i + 1]["norm"] in _CORRECTION_MARKERS
            and tokens[i]["norm"] not in _CORRECTION_MARKERS
            and tokens[i]["norm"] != tokens[i + 2]["norm"]
        ):
            reliable = tokens[i]["reliable"] and tokens[i + 1]["reliable"]
            matches.append({
                "kind": "correction",
                "norm": f"{tokens[i]['norm']} {tokens[i + 1]['norm']}",
                "corrected": tokens[i + 2]["norm"],
                "reliable": reliable,
                "start": tokens[i]["start"] if reliable else None,
                "end": tokens[i + 1]["end"] if reliable else None,
                "length": 2,
            })
            i += 3
            continue

        # 2) Repeated short phrase / fragment: tokens[i:i+k] == tokens[i+k:i+2k].
        phrase_matched = False
        for k in _PHRASE_LENGTHS:
            if i + 2 * k <= n and _span_norms(tokens, i, k) == _span_norms(tokens, i + k, k):
                reliable = _span_reliable(tokens, i, 2 * k)
                matches.append({
                    "kind": "phrase",
                    "norm": " ".join(_span_norms(tokens, i, k)),
                    "reliable": reliable,
                    "start": tokens[i]["start"] if reliable else None,
                    "end": tokens[i + k - 1]["end"] if reliable else None,
                    "length": k,
                })
                i += 2 * k
                phrase_matched = True
                break
        if phrase_matched:
            continue

        # 3) Immediate repeated word: tokens[i] == tokens[i+1].
        if (
            i + 1 < n
            and tokens[i]["norm"] == tokens[i + 1]["norm"]
            and tokens[i]["norm"] not in _MEANINGFUL_REPEATS
        ):
            reliable = tokens[i]["reliable"] and tokens[i + 1]["reliable"]
            matches.append({
                "kind": "word",
                "norm": tokens[i]["norm"],
                "reliable": reliable,
                "start": tokens[i]["start"] if reliable else None,
                "end": tokens[i]["end"] if reliable else None,
                "length": 1,
            })
            i += 2
            continue

        i += 1

    return matches


def _classify(match: dict) -> tuple[str, float, str, str]:
    """Return (classification, confidence, risk, uncertainty) for a match."""
    reliable = match["reliable"]
    kind = match["kind"]

    if kind == "word":
        if not reliable:
            return (
                "uncertain",
                0.3,
                "High - timestamps unreliable; verify before cutting",
                "Word-level timestamps missing or invalid; using segment-level estimate",
            )
        if match["norm"] in _CLEARLY_REDUNDANT_WORDS:
            return (
                "potentially_removable",
                0.85,
                "Low - repeated function word is clearly redundant",
                "None - clear redundancy",
            )
        return (
            "review_worthy",
            0.5,
            "Medium - may be emphasis or a meaningful repetition",
            "Confirm the immediate repetition is unintentional",
        )

    if kind == "phrase":
        if reliable:
            return (
                "review_worthy",
                0.5,
                "Medium - could be emphasis or a genuine restart",
                "Phrase repetition may be intentional; confirm before removal",
            )
        return (
            "uncertain",
            0.3,
            "High - timestamps unreliable; verify before cutting",
            "Word-level timestamps missing or invalid; using segment-level estimate",
        )

    # kind == "correction"
    if reliable:
        return (
            "review_worthy",
            0.55,
            "Medium - self-correction; confirm the intended wording",
            "Automated correction may alter the speaker's intended meaning",
        )
    return (
        "uncertain",
        0.3,
        "High - timestamps unreliable; verify before cutting",
        "Word-level timestamps missing or invalid; using segment-level estimate",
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

    if match["kind"] == "word":
        reason = f"Immediately repeated word '{match['norm']}'{timestamp_note}"
    elif match["kind"] == "phrase":
        reason = f"Repeated short phrase '{match['norm']}'{timestamp_note}"
    else:
        reason = (
            f"Self-correction: '{match['norm']}' abandoned before "
            f"'{match['corrected']}'{timestamp_note}"
        )

    rec_id = compute_recommendation_id(job_id, start, end, classification)

    return Recommendation(
        id=rec_id,
        type=REPETITION_RECOMMENDATION_TYPE,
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


def detect_repetition_recommendations(
    transcript: dict | None,
    job_id: str | None = None,
    settings: dict | None = None,
) -> list[Recommendation]:
    """Detect speech repetitions / self-corrections and return recommendations.

    Args:
        transcript: Transcript dict from the transcription module.
        job_id: Optional job ID for deterministic recommendation IDs.
        settings: Optional settings dict. Supports
            ``settings["editing_intelligence"]["repetition_detection"]["enabled"]``
            (default True) and ``...["max_detections"]`` (default 200).

    Returns:
        A deterministically ordered list of Recommendation objects. Empty when
        the transcript is missing/invalid or detection is disabled.
    """
    valid, error = validate_transcript(transcript)
    if not valid:
        logger.info("Repetition detection skipped: invalid transcript (%s)", error)
        return []

    repetition_cfg: dict = {}
    if settings:
        repetition_cfg = (
            settings.get("editing_intelligence", {}).get("repetition_detection", {})
            or {}
        )
    if not repetition_cfg.get("enabled", True):
        return []

    try:
        max_detections = int(
            repetition_cfg.get("max_detections", _DEFAULT_MAX_DETECTIONS)
        )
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
            "Limiting repetition recommendations from %d to %d",
            len(recommendations), max_detections,
        )
        recommendations = recommendations[:max_detections]

    return recommendations