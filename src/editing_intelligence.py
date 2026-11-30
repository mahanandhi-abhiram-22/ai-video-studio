"""Editing Intelligence module for AI Video Studio.

Analyzes transcript data and silence intervals to classify pauses
and produce structured edit recommendations.

IMPORTANT: This module performs ANALYSIS ONLY. It does not modify
any video or audio files. It produces recommendations for human review.
"""

import hashlib
import json
import logging
from dataclasses import dataclass, asdict
from typing import Any

from protection_detection import assess_protection, _PROTECTION_MAX_CONFIDENCE

logger = logging.getLogger(__name__)


@dataclass
class Recommendation:
    """Structured edit recommendation."""
    id: str
    type: str
    classification: str
    start: float
    end: float
    duration: float
    confidence: float
    reason: str
    transcript_context_before: str
    transcript_context_after: str
    risk: str
    uncertainty: str
    review_status: str = "pending"
    protected: bool = False
    refined_start: float | None = None
    refined_end: float | None = None
    refinement_applied: bool = False
    refinement_reason: str = ""


VALID_CLASSIFICATIONS = frozenset({
    "natural_pause",
    "review_worthy",
    "potentially_removable",
    "long_silence",
    "uncertain",
})

VALID_REVIEW_STATUSES = frozenset({
    "pending",
    "accepted",
    "rejected",
    "modified",
})


def validate_transcript(transcript: dict | None) -> tuple[bool, str | None]:
    """Validate transcript data structure.

    Returns (is_valid, error_message).
    Validates overall structure but not individual segment values
    (those are checked during analysis).
    """
    if transcript is None:
        return False, "Transcript is None"

    if not isinstance(transcript, dict):
        return False, "Transcript must be a dictionary"

    if not transcript.get("success", False):
        return False, f"Transcription failed: {transcript.get('error', 'unknown error')}"

    segments = transcript.get("segments")
    if not isinstance(segments, list):
        return False, "Transcript 'segments' must be a list"

    return True, None


def validate_silence(silence: dict | None) -> tuple[bool, str | None]:
    """Validate silence data structure.

    Returns (is_valid, error_message).
    Validates overall structure but not individual interval values
    (those are checked during analysis).
    """
    if silence is None:
        return False, "Silence data is None"

    if not isinstance(silence, dict):
        return False, "Silence data must be a dictionary"

    if not silence.get("success", False):
        return False, f"Silence detection failed: {silence.get('error', 'unknown error')}"

    intervals = silence.get("silence_intervals")
    if not isinstance(intervals, list):
        return False, "Silence 'silence_intervals' must be a list"

    return True, None


def get_transcript_context(
    segments: list[dict],
    time: float,
    window: float = 5.0,
    max_chars: int = 100,
    before: bool = True,
) -> str:
    """Get transcript text context before or after a given time."""
    if not segments:
        return ""

    context_parts = []
    current_len = 0

    if before:
        # Find segments ending before or at the time
        relevant = [s for s in segments if s.get("end", 0) <= time + 0.01]
        relevant = sorted(relevant, key=lambda s: s.get("end", 0), reverse=True)
        for seg in relevant:
            text = seg.get("text", "").strip()
            if text:
                if current_len + len(text) > max_chars:
                    text = text[-(max_chars - current_len):]
                context_parts.insert(0, text)
                current_len += len(text)
                if current_len >= max_chars:
                    break
    else:
        # Find segments starting at or after the time
        relevant = [s for s in segments if s.get("start", 0) >= time - 0.01]
        relevant = sorted(relevant, key=lambda s: s.get("start", 0))
        for seg in relevant:
            text = seg.get("text", "").strip()
            if text:
                if current_len + len(text) > max_chars:
                    text = text[:max_chars - current_len]
                context_parts.append(text)
                current_len += len(text)
                if current_len >= max_chars:
                    break

    return " ".join(context_parts).strip()


def has_word_timestamp_overlap(
    segments: list[dict],
    silence_start: float,
    silence_end: float,
) -> bool:
    """Check if any word timestamps overlap with the silence interval."""
    for seg in segments:
        words = seg.get("words", [])
        for word in words:
            w_start = word.get("start")
            w_end = word.get("end")
            if w_start is not None and w_end is not None:
                # Word overlaps with silence interval
                if not (w_end <= silence_start or w_start >= silence_end):
                    return True
    return False


def get_sentence_boundary_info(
    segments: list[dict],
    time: float,
    tolerance: float = 0.5,
) -> tuple[bool, bool]:
    """Check if time is near a sentence boundary.

    Returns (is_before_boundary, is_after_boundary).
    """
    if not segments:
        return False, False

    before_boundary = False
    after_boundary = False

    for seg in segments:
        text = seg.get("text", "").strip()
        end_time = seg.get("end", 0)
        start_time = seg.get("start", 0)

        # Check if segment ends near the time (sentence end before silence)
        if abs(end_time - time) <= tolerance:
            # Check if text ends with sentence-ending punctuation
            if text and text[-1] in ".!?":
                before_boundary = True

        # Check if segment starts near the time (sentence start after silence)
        if abs(start_time - time) <= tolerance:
            # Check if text starts with capital letter (likely sentence start)
            if text and text[0].isupper():
                after_boundary = True

    return before_boundary, after_boundary


def compute_recommendation_id(
    job_id: str | None,
    start: float,
    end: float,
    classification: str,
) -> str:
    """Compute deterministic ID for a recommendation.

    Same input data produces same ID.
    """
    key = f"{job_id or 'unknown'}:{start:.3f}:{end:.3f}:{classification}"
    return "rec_" + hashlib.sha256(key.encode()).hexdigest()[:12]


def _classify_pause_core(
    silence_start: float,
    silence_end: float,
    silence_duration: float,
    segments: list[dict],
    min_pause_duration: float = 1.5,
    long_pause_threshold: float = 5.0,
    sentence_tolerance: float = 0.5,
) -> tuple[str, float, str, str, str]:
    """Classify a pause based on duration and transcript context.

    Returns (classification, confidence, reason, risk, uncertainty).
    """
    has_transcript = len(segments) > 0
    has_words = any(seg.get("words") for seg in segments)

    # Check for word overlap
    word_overlap = has_word_timestamp_overlap(segments, silence_start, silence_end)

    # Check sentence boundaries
    before_boundary, after_boundary = get_sentence_boundary_info(
        segments, silence_start, sentence_tolerance
    )
    _, after_boundary_end = get_sentence_boundary_info(
        segments, silence_end, sentence_tolerance
    )
    sentence_boundary = before_boundary and after_boundary_end

    # Check if silence is between transcript segments (speech gap)
    is_speech_gap = False
    for i in range(len(segments) - 1):
        curr_end = segments[i].get("end", 0)
        next_start = segments[i + 1].get("start", 0)
        if abs(curr_end - silence_start) < 0.1 and abs(next_start - silence_end) < 0.1:
            is_speech_gap = True
            break

    # --- Classification Logic ---

    # Invalid/negative duration handled upstream

    if silence_duration < min_pause_duration:
        return (
            "natural_pause",
            0.9,
            f"Short pause ({silence_duration:.1f}s) below threshold ({min_pause_duration}s)",
            "Very low - likely natural speech rhythm",
            "None - well below minimum threshold",
        )

    if word_overlap:
        return (
            "uncertain",
            0.2,
            f"Pause ({silence_duration:.1f}s) overlaps with word timestamps - may be transcription artifact",
            "High - cutting could remove speech",
            "Word timestamps suggest speech during this interval",
        )

    if not has_transcript:
        # No transcript - conservative classification based only on silence
        if silence_duration >= long_pause_threshold:
            return (
                "long_silence",
                0.4,
                f"Long silence ({silence_duration:.1f}s) with no transcript context",
                "Medium - could be intentional silence or extended pause",
                "No transcript available to assess speech context",
            )
        else:
            return (
                "uncertain",
                0.3,
                f"Silence ({silence_duration:.1f}s) with no transcript context",
                "Medium - cannot verify if speech is present",
                "No transcript available for validation",
            )

    # With transcript available
    if sentence_boundary:
        if silence_duration >= long_pause_threshold:
            return (
                "potentially_removable",
                0.65,
                f"Long pause ({silence_duration:.1f}s) at sentence boundary",
                "Low-Medium - sentence boundary suggests natural break",
                "Punctuation-based boundary detection is imperfect",
            )
        else:
            return (
                "review_worthy",
                0.5,
                f"Medium pause ({silence_duration:.1f}s) at sentence boundary",
                "Low - likely natural sentence pause",
                "May be intentional for pacing or emphasis",
            )

    if is_speech_gap:
        if silence_duration >= long_pause_threshold:
            return (
                "potentially_removable",
                0.6,
                f"Long gap ({silence_duration:.1f}s) between speech segments",
                "Medium - no sentence boundary detected",
                "Gap may contain breaths or non-speech sounds",
            )
        else:
            return (
                "review_worthy",
                0.45,
                f"Medium gap ({silence_duration:.1f}s) between speech segments",
                "Low-Medium - could be natural pause",
                "No sentence boundary punctuation detected",
            )

    # Default: silence interval not aligned with clear speech boundaries
    if silence_duration >= long_pause_threshold:
        return (
            "long_silence",
            0.4,
            f"Long silence ({silence_duration:.1f}s) not aligned with speech boundaries",
            "Medium - could be intentional or removable",
            "Unclear relationship to speech structure",
        )
    else:
        return (
            "review_worthy",
            0.35,
            f"Pause ({silence_duration:.1f}s) not clearly aligned with speech structure",
            "Low-Medium - requires human judgment",
            "No clear transcript alignment found",
        )


def classify_pause(
    silence_start: float,
    silence_end: float,
    silence_duration: float,
    segments: list[dict],
    min_pause_duration: float = 1.5,
    long_pause_threshold: float = 5.0,
    sentence_tolerance: float = 0.5,
    context_enrichment: bool = True,
) -> tuple[str, float, str, str, str]:
    """Classify a pause and (optionally) enrich it with speech context.

    Delegates to :func:`_classify_pause_core` for the classification, then
    augments ``reason``/``risk``/``uncertainty`` using surrounding speech
    context (Phase 5.3). Enrichment never changes the ``classification`` or
    ``confidence``, so recommendation IDs remain stable.

    Returns (classification, confidence, reason, risk, uncertainty).
    """
    classification, confidence, reason, risk, uncertainty = _classify_pause_core(
        silence_start,
        silence_end,
        silence_duration,
        segments,
        min_pause_duration,
        long_pause_threshold,
        sentence_tolerance,
    )

    if context_enrichment and segments:
        try:
            from context_analysis import enrich_pause_context

            before_boundary, _ = get_sentence_boundary_info(
                segments, silence_start, sentence_tolerance
            )
            _, after_boundary = get_sentence_boundary_info(
                segments, silence_end, sentence_tolerance
            )
            enrichment = enrich_pause_context(
                segments,
                silence_start,
                silence_end,
                before_boundary,
                after_boundary,
                sentence_tolerance,
            )
            if enrichment["note"]:
                reason = reason + enrichment["note"]
            if enrichment["risk"]:
                risk = enrichment["risk"]
            if enrichment["uncertainty"]:
                uncertainty = enrichment["uncertainty"]
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Context enrichment skipped: %s", exc)

    return classification, confidence, reason, risk, uncertainty


def analyze_silence_intervals(
    transcript: dict | None,
    silence: dict | None,
    min_pause_duration: float = 1.5,
    long_pause_threshold: float = 5.0,
    sentence_tolerance: float = 0.5,
    job_id: str | None = None,
    context_enrichment: bool = True,
    protection_enabled: bool = True,
) -> list[Recommendation]:
    """Analyze silence intervals and produce recommendations.

    This is the main entry point for pause analysis.
    """
    recommendations = []

    # Validate inputs
    transcript_valid, transcript_error = validate_transcript(transcript) if transcript else (False, "No transcript")
    silence_valid, silence_error = validate_silence(silence) if silence else (False, "No silence data")

    if not silence_valid:
        logger.warning("Invalid silence data: %s", silence_error)
        # If we have transcript but no silence, we can still analyze speech gaps
        if not transcript_valid:
            return recommendations

    segments = transcript.get("segments", []) if transcript_valid else []
    silence_intervals = silence.get("silence_intervals", []) if silence_valid else []

    # Analyze each silence interval
    for interval in silence_intervals:
        try:
            start = float(interval["start"])
            end = float(interval["end"])
            duration = float(interval["duration"])
        except (KeyError, ValueError, TypeError) as e:
            logger.warning("Skipping silence interval with missing/invalid fields: %s", e)
            continue

        # Skip invalid intervals
        if start < 0 or end < 0 or duration < 0 or end < start:
            logger.warning("Skipping invalid silence interval: start=%s, end=%s", start, end)
            continue

        # Skip very short intervals
        if duration < min_pause_duration:
            continue

        classification, confidence, reason, risk, uncertainty = classify_pause(
            start, end, duration, segments,
            min_pause_duration, long_pause_threshold, sentence_tolerance,
            context_enrichment,
        )

        # Get transcript context
        context_before = get_transcript_context(segments, start, before=True)
        context_after = get_transcript_context(segments, end, before=False)

        # Phase 5.4: meaningful speech and pause protection.
        # Downgrade removal-eligible pauses that could harm meaning, delivery,
        # structure, emphasis, or rhythm; annotate others without reclassifying.
        is_protected = False
        if protection_enabled and segments:
            is_protected = False
            before_boundary, after_boundary = get_sentence_boundary_info(
                segments, start, sentence_tolerance
            )
            protection = assess_protection(
                segments,
                start,
                end,
                duration,
                classification,
                before_boundary,
                after_boundary,
                sentence_tolerance,
            )
            if protection["protected"]:
                is_protected = True
                if classification in ("potentially_removable", "long_silence"):
                    classification = "review_worthy"
                    confidence = min(
                        confidence * protection["confidence_factor"],
                        _PROTECTION_MAX_CONFIDENCE,
                    )
                    if protection["reasons"]:
                        reason = reason + " [Protected: " + "; ".join(
                            protection["reasons"]
                        ) + "]"
                    if protection["risk"]:
                        risk = protection["risk"]
                else:
                    if protection["reasons"]:
                        reason = reason + " [Protected: " + "; ".join(
                            protection["reasons"]
                        ) + "]"
                    if protection["risk"] and not risk:
                        risk = protection["risk"]

        rec_id = compute_recommendation_id(job_id, start, end, classification)

        rec = Recommendation(
            id=rec_id,
            type="pause_analysis",
            classification=classification,
            start=start,
            end=end,
            duration=duration,
            confidence=round(confidence, 2),
            reason=reason,
            transcript_context_before=context_before,
            transcript_context_after=context_after,
            risk=risk,
            uncertainty=uncertainty,
            review_status="pending",
            protected=is_protected,
        )
        recommendations.append(rec)

    # Also analyze speech gaps not covered by silence detection
    # (gaps between transcript segments where no silence was detected)
    if transcript_valid and len(segments) > 1:
        for i in range(len(segments) - 1):
            curr_end = float(segments[i].get("end", 0))
            next_start = float(segments[i + 1].get("start", 0))
            gap_duration = next_start - curr_end

            if gap_duration < min_pause_duration:
                continue

            # Check if this gap is already covered by a silence interval
            covered = False
            for interval in silence_intervals:
                s_start = float(interval["start"])
                s_end = float(interval["end"])
                if s_start <= curr_end + 0.1 and s_end >= next_start - 0.1:
                    covered = True
                    break

            if covered:
                continue

            # Analyze this speech gap
            classification, confidence, reason, risk, uncertainty = classify_pause(
                curr_end, next_start, gap_duration, segments,
                min_pause_duration, long_pause_threshold, sentence_tolerance
            )

            # Override classification for speech gaps without silence detection
            if classification == "natural_pause":
                classification = "review_worthy"
                confidence = min(confidence, 0.4)
                reason = f"Speech gap ({gap_duration:.1f}s) without detected silence"
                uncertainty = "No silence detection confirmation; may be continuous speech"

            context_before = get_transcript_context(segments, curr_end, before=True)
            context_after = get_transcript_context(segments, next_start, before=False)

            rec_id = compute_recommendation_id(job_id, curr_end, next_start, f"{classification}_gap")

            rec = Recommendation(
                id=rec_id,
                type="speech_gap_analysis",
                classification=classification,
                start=curr_end,
                end=next_start,
                duration=gap_duration,
                confidence=round(confidence, 2),
                reason=reason,
                transcript_context_before=context_before,
                transcript_context_after=context_after,
                risk=risk,
                uncertainty=uncertainty,
                review_status="pending",
            )
            recommendations.append(rec)

    # Sort by start time
    recommendations.sort(key=lambda r: r.start)

    # Remove overlapping/duplicate recommendations (keep higher confidence)
    filtered = []
    for rec in recommendations:
        overlaps = False
        for existing in filtered:
            # Check for overlap
            if not (rec.end <= existing.start or rec.start >= existing.end):
                # Overlapping - keep the one with higher confidence
                if rec.confidence > existing.confidence:
                    filtered.remove(existing)
                    filtered.append(rec)
                overlaps = True
                break
        if not overlaps:
            filtered.append(rec)

    return filtered


def _merge_extra_recommendations(
    base: list[Recommendation],
    extras: list[Recommendation],
) -> list[Recommendation]:
    """Merge extra recommendations into *base* without disturbing it.

    Existing (silence/speech-gap) recommendations are always preserved. An
    extra recommendation (filler or repetition) is added only when it does not
    overlap any already kept recommendation, so these detectors can never drop
    or override an existing recommendation or each other. The result is sorted
    by start.
    """
    merged = list(base)
    for extra in extras:
        overlaps = any(
            not (extra.end <= kept.start or extra.start >= kept.end)
            for kept in merged
        )
        if not overlaps:
            merged.append(extra)
    merged.sort(key=lambda r: (r.start, r.end, r.id))
    return merged


def analyze_editing_intelligence(
    transcript: dict | None,
    silence: dict | None,
    settings: dict | None = None,
    job_id: str | None = None,
) -> dict:
    """Main entry point for editing intelligence analysis.

    Args:
        transcript: Transcript data from transcription module
        silence: Silence data from silence_detection module
        settings: Optional settings dict with thresholds
        job_id: Optional job ID for deterministic recommendation IDs

    Returns:
        Dict with recommendations and analysis metadata
    """
    # Default thresholds from settings or built-in defaults
    min_pause = 1.5
    long_pause = 5.0
    sentence_tol = 0.5
    context_enrichment = True
    protection_enabled = True

    if settings:
        # Primary: editing_intelligence section
        ei_settings = settings.get("editing_intelligence", {})
        if ei_settings:
            min_pause = ei_settings.get("min_pause_duration", min_pause)
            long_pause = ei_settings.get("long_pause_threshold", long_pause)
            sentence_tol = ei_settings.get("sentence_boundary_tolerance", sentence_tol)
            context_enrichment = (
                ei_settings.get("context_enrichment", {}).get("enabled", True)
            )
            protection_enabled = (
                ei_settings.get("protection", {}).get("enabled", True)
            )
        else:
            # Fallback: edit_suggestions section
            es_settings = settings.get("edit_suggestions", {})
            if es_settings:
                min_pause = es_settings.get("min_pause_duration", min_pause)
            # long_pause and sentence_tol stay at defaults

    recommendations = analyze_silence_intervals(
        transcript=transcript,
        silence=silence,
        min_pause_duration=min_pause,
        long_pause_threshold=long_pause,
        sentence_tolerance=sentence_tol,
        job_id=job_id,
        context_enrichment=context_enrichment,
        protection_enabled=protection_enabled,
    )

    # Phase 5.1 / 5.2: add conservative filler-word and repetition
    # recommendations. Imported lazily to avoid circular imports
    # (those modules import this one). Each detector is isolated so a failure
    # in one never suppresses the others.
    try:
        from filler_detection import detect_filler_recommendations

        filler_recommendations = detect_filler_recommendations(
            transcript=transcript,
            job_id=job_id,
            settings=settings,
        )
        recommendations = _merge_extra_recommendations(
            recommendations, filler_recommendations
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Filler detection failed and was skipped: %s", exc)

    try:
        from repetition_detection import detect_repetition_recommendations

        repetition_recommendations = detect_repetition_recommendations(
            transcript=transcript,
            job_id=job_id,
            settings=settings,
        )
        recommendations = _merge_extra_recommendations(
            recommendations, repetition_recommendations
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Repetition detection failed and was skipped: %s", exc)

    # Phase 5.5: additive boundary refinement. Original boundaries, IDs,
    # protection status, and review decisions are preserved; refinement is
    # stored in separate fields and only applied to pause/speech-gap
    # recommendations (filler and repetition recommendations are intentionally
    # not refined by this phase). Refinement never reclassifies or
    # auto-accepts anything.
    refinement_cfg = {
        "enabled": False,
        "snap_tolerance": 0.0,
        "boundary_tolerance": 0.0,
        "min_keep_duration": 0.0,
    }
    try:
        from boundary_refinement import (
            apply_boundary_refinement,
            load_boundary_refinement_settings,
        )

        refinement_settings = load_boundary_refinement_settings(settings)
        recommendations = apply_boundary_refinement(
            recommendations, transcript, refinement_settings,
        )
        refinement_cfg = {
            "enabled": refinement_settings.enabled,
            "snap_tolerance": refinement_settings.snap_tolerance,
            "boundary_tolerance": refinement_settings.boundary_tolerance,
            "min_keep_duration": refinement_settings.min_keep_duration,
        }
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Boundary refinement skipped: %s", exc)

    # Build summary
    by_classification: dict[str, int] = {}
    for rec in recommendations:
        by_classification[rec.classification] = by_classification.get(rec.classification, 0) + 1

    total_cut_duration = sum(r.duration for r in recommendations
                             if r.classification in ("potentially_removable", "long_silence"))

    return {
        "recommendations": [asdict(r) for r in recommendations],
        "total_recommendations": len(recommendations),
        "by_classification": by_classification,
        "total_recommended_cut_duration": round(total_cut_duration, 2),
        "settings_used": {
            "min_pause_duration": min_pause,
            "long_pause_threshold": long_pause,
            "sentence_boundary_tolerance": sentence_tol,
            "protection_enabled": protection_enabled,
            "boundary_refinement": refinement_cfg,
        },
        "has_transcript": transcript is not None and transcript.get("success", False),
        "has_silence": silence is not None and silence.get("success", False),
    }