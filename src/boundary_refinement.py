"""Boundary refinement for edit recommendations (Phase 5.5).

Conservative, evidence-based adjustment of recommendation start/end boundaries
using reliable word-level timestamps and sentence-boundary context.

Design goals
------------
- Additive only: original ``start``/``end``/``duration`` and the
  recommendation ``id`` are never changed. Refinement is stored in separate
  fields (``refined_start``, ``refined_end``, ``refinement_applied``,
  ``refinement_reason``).
- Analysis only: no media, EDL, database, or network access.
- Conservative: refinement requires sufficient timestamp reliability and
  contextual evidence. Boundaries only move toward adjacent reliable words
  when the gap is within a small snap tolerance, and never across meaningful
  speech. Refinement never expands a removal into a word.
- Deterministic: identical input always yields identical output.
- Backward compatible: when disabled or when evidence is insufficient,
  original boundaries are used and IDs/review/eligibility behavior is
  unchanged.
"""

import logging
import math
from dataclasses import dataclass
from typing import Any

from editing_intelligence import Recommendation, get_sentence_boundary_info

logger = logging.getLogger(__name__)

# Recommendation types eligible for boundary refinement. Filler-word and
# repetition recommendations are deliberately excluded (Phase 5.5 section 6):
# their boundaries already use word-level timestamps when available, and
# refinement is not extended to them without separate evidence of safety.
REFINABLE_TYPES = frozenset({"pause_analysis", "speech_gap_analysis"})

_DEFAULT_ENABLED = True
_DEFAULT_SNAP_TOLERANCE = 0.10          # seconds: max gap to snap across
_DEFAULT_BOUNDARY_TOLERANCE = 0.25      # seconds: sentence-boundary context
_DEFAULT_MIN_KEEP_DURATION = 1.0        # seconds: minimum keep-segment duration

# Change smaller than this is treated as "no adjustment".
_NOOP_EPSILON = 1e-6


@dataclass
class BoundaryRefinementSettings:
    """Configuration for boundary refinement.

    All values are conservative by design. Tolerances are small so refinement
    only fires when a reliable word sits immediately adjacent to a boundary.
    """

    enabled: bool = _DEFAULT_ENABLED
    snap_tolerance: float = _DEFAULT_SNAP_TOLERANCE
    boundary_tolerance: float = _DEFAULT_BOUNDARY_TOLERANCE
    min_keep_duration: float = _DEFAULT_MIN_KEEP_DURATION


@dataclass
class RefinementResult:
    """Outcome of refining a single recommendation's boundaries."""

    refined_start: float | None
    refined_end: float | None
    refinement_applied: bool
    refinement_reason: str
    valid: bool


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


def _word_timestamps(segments: list[dict] | None) -> list[tuple[float, float]]:
    """Return sorted ``(start, end)`` pairs for reliable word timestamps.

    A word is reliable only when both timestamps are present, finite,
    non-negative, and ``end > start``. Malformed or missing timestamps are
    dropped rather than guessed.
    """
    words: list[tuple[float, float]] = []
    for segment in segments or []:
        if not isinstance(segment, dict):
            continue
        for word in segment.get("words") or []:
            if not isinstance(word, dict):
                continue
            w_start = _safe_float(word.get("start"))
            w_end = _safe_float(word.get("end"))
            if w_start is None or w_end is None:
                continue
            if w_start < 0.0 or w_end < 0.0 or w_end <= w_start:
                continue
            words.append((w_start, w_end))
    words.sort(key=lambda pair: (pair[0], pair[1]))
    return words


def _bounds_valid(refined_start: float | None, refined_end: float | None) -> bool:
    """Return True when refined boundaries are finite and consistently ordered."""
    if refined_start is None or refined_end is None:
        return False
    if not (math.isfinite(refined_start) and math.isfinite(refined_end)):
        return False
    if refined_start < 0.0 or refined_end < 0.0:
        return False
    if refined_start > refined_end:
        return False
    return True


def refine_boundaries(
    start: float,
    end: float,
    segments: list[dict] | None,
    settings: BoundaryRefinementSettings | None = None,
) -> RefinementResult:
    """Refine one pause/speech-gap boundary pair using word timestamps.

    Rules (all conservative):
    - Refinement is skipped when disabled, when there are no reliable word
      timestamps, or when the evidence is insufficient.
    - The start may move earlier only to the end of the last reliable word
      finishing at or before the original start, and only when the remaining
      gap is within ``snap_tolerance``. The cut then lands exactly when the
      preceding word finishes; no speech is clipped.
    - The end may move later only to the start of the first reliable word
      starting at or after the original end, and only when the gap is within
      ``snap_tolerance``.
    - Boundaries never move across a word, never expand into meaningful
      speech, and never cross each other.
    - Sentence/phrase context is used as corroborating evidence only; it never
      moves a boundary by itself and capitalization/punctuation is not
      treated as infallible.
    - Already clean boundaries (gap below :data:`_NOOP_EPSILON`) are left
      alone so refinement is not applied unnecessarily.

    Returns a :class:`RefinementResult`; original boundaries are always
    preserved by the caller.
    """
    if settings is None:
        settings = BoundaryRefinementSettings()

    original_start = float(start)
    original_end = float(end)
    refined_start = original_start
    refined_end = original_end
    reason_parts: list[str] = []

    if not settings.enabled:
        return RefinementResult(
            None, None, False, "Boundary refinement disabled", True,
        )

    if original_end < original_start or not (
        math.isfinite(original_start) and math.isfinite(original_end)
    ):
        return RefinementResult(
            None, None, False,
            "Invalid original boundaries; refinement skipped", True,
        )

    words = _word_timestamps(segments)
    if not words:
        return RefinementResult(
            None, None, False,
            "No reliable word timestamps; refinement skipped", True,
        )

    # Sentence/phrase context: corroborating evidence only. It never moves a
    # boundary and is never treated as infallible.
    before_boundary, _ = get_sentence_boundary_info(
        segments, original_start, settings.boundary_tolerance
    )
    _, after_boundary = get_sentence_boundary_info(
        segments, original_end, settings.boundary_tolerance
    )
    if before_boundary:
        reason_parts.append("start corroborated by sentence boundary")
    if after_boundary:
        reason_parts.append("end corroborated by sentence boundary")

    # START: snap earlier to the end of the last reliable word finishing at or
    # before the original start. The gap (start - word_end) is silence between
    # the word finishing and the detected silence, so moving the start to the
    # word end expands the removal only into non-speech and never clips the
    # preceding word.
    preceding = [w for w in words if w[1] <= original_start]
    if preceding:
        word_end = max(w[1] for w in preceding)
        gap = original_start - word_end
        if 0.0 <= gap <= settings.snap_tolerance and gap > _NOOP_EPSILON:
            refined_start = word_end
            reason_parts.append(
                f"start snapped to word end at {word_end:.3f}s (gap {gap:.3f}s)"
            )

    # END: snap later to the start of the first reliable word starting at or
    # after the original end. The gap (word_start - end) is silence between
    # the detected silence and the next word, so moving the end to the word
    # start expands the removal only into non-speech and never clips the
    # following word.
    following = [w for w in words if w[0] >= original_end]
    if following:
        word_start = min(w[0] for w in following)
        gap = word_start - original_end
        if 0.0 <= gap <= settings.snap_tolerance and gap > _NOOP_EPSILON:
            refined_end = word_start
            reason_parts.append(
                f"end snapped to word start at {word_start:.3f}s (gap {gap:.3f}s)"
            )

    applied = (
        abs(refined_start - original_start) > _NOOP_EPSILON
        or abs(refined_end - original_end) > _NOOP_EPSILON
    )

    # Sanity check: no reliable word may lie inside the refined interval
    # (that would mean speech was clipped or swallowed).
    for w_start, w_end in words:
        if not (w_end <= refined_start + _NOOP_EPSILON
                or w_start >= refined_end - _NOOP_EPSILON):
            logger.debug(
                "Refinement rejected: word (%s, %s) overlaps refined interval (%s, %s)",
                w_start, w_end, refined_start, refined_end,
            )
            return RefinementResult(
                None, None, False,
                "Refined boundaries would overlap a word; refinement skipped", True,
            )

    if not _bounds_valid(refined_start, refined_end):
        return RefinementResult(
            None, None, False,
            "Refined boundaries invalid; refinement skipped", True,
        )

    if applied:
        reason = "; ".join(reason_parts) if reason_parts else "boundaries refined"
        return RefinementResult(
            refined_start, refined_end, True, reason, True,
        )

    return RefinementResult(
        None, None, False,
        "Boundaries already clean; no refinement applied", True,
    )


def apply_boundary_refinement(
    recommendations: list[Recommendation],
    transcript: dict | None,
    settings: BoundaryRefinementSettings | None = None,
) -> list[Recommendation]:
    """Attach additive refinement fields to eligible recommendations.

    Original ``start``/``end``/``duration`` and ``id`` are preserved.
    Only types in :data:`REFINABLE_TYPES` are refined; filler-word and
    repetition recommendations are left untouched. Recommendations are never
    reclassified, protected status is untouched, and review decisions are
    retained.
    """
    if settings is None:
        settings = BoundaryRefinementSettings()

    segments = transcript.get("segments", []) if isinstance(transcript, dict) else []

    refined_recommendations: list[Recommendation] = []
    for rec in recommendations:
        if rec.type not in REFINABLE_TYPES:
            refined_recommendations.append(rec)
            continue

        result = refine_boundaries(
            rec.start, rec.end, segments, settings,
        )

        rec_dict = rec.__dict__.copy()
        rec_dict["refined_start"] = result.refined_start
        rec_dict["refined_end"] = result.refined_end
        rec_dict["refinement_applied"] = result.refinement_applied
        rec_dict["refinement_reason"] = result.refinement_reason
        refined_recommendations.append(Recommendation(**rec_dict))

    return refined_recommendations


__all__ = [
    "BoundaryRefinementSettings",
    "RefinementResult",
    "REFINABLE_TYPES",
    "load_boundary_refinement_settings",
    "refine_boundaries",
    "apply_boundary_refinement",
    "_bounds_valid",
    "_word_timestamps",
]


def load_boundary_refinement_settings(
    settings: dict | None,
) -> BoundaryRefinementSettings:
    """Read boundary-refinement settings from the pipeline settings dict.

    Missing or unreadable values fall back to conservative defaults. Unknown
    keys are ignored.
    """
    cfg: dict = {}
    if settings:
        ei = settings.get("editing_intelligence")
        if isinstance(ei, dict):
            cfg = ei.get("boundary_refinement", {}) or {}
        if not isinstance(cfg, dict):
            cfg = {}

    def _float(key: str, default: float) -> float:
        try:
            result = float(cfg.get(key, default))
        except (TypeError, ValueError):
            return default
        if not math.isfinite(result):
            return default
        return max(0.0, result)

    return BoundaryRefinementSettings(
        enabled=bool(cfg.get("enabled", _DEFAULT_ENABLED)),
        snap_tolerance=_float("snap_tolerance", _DEFAULT_SNAP_TOLERANCE),
        boundary_tolerance=_float("boundary_tolerance", _DEFAULT_BOUNDARY_TOLERANCE),
        min_keep_duration=_float("min_keep_duration", _DEFAULT_MIN_KEEP_DURATION),
    )
