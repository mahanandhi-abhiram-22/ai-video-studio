"""Edit Decision List (EDL) module for AI Video Studio.

Converts editing recommendations into a structured, versioned, validated,
and safely persisted JSON document.

IMPORTANT: The EDL is a PLANNING DOCUMENT ONLY. It does not cut, render,
modify, or alter any video or audio files.
"""

import json
import logging
import math
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, fields, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

EDL_SCHEMA_VERSION = "1.0"
VALID_RECOMMENDATION_TYPES = frozenset({
    "pause_analysis",
    "speech_gap_analysis",
    "filler_word",
    "repetition",
})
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


@dataclass
class EDLRecommendation:
    """Recommendation structure stored in EDL document."""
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


@dataclass
class EDLSummary:
    """Summary statistics for the EDL."""
    total_recommendations: int
    by_classification: dict[str, int]
    by_review_status: dict[str, int]
    total_proposed_duration: float
    total_potentially_removable_duration: float


@dataclass
class EDLDocument:
    """Complete Edit Decision List document."""
    schema_version: str
    job_id: str
    source_video: str
    source_duration: float
    created_at: str
    updated_at: str
    recommendations: list[EDLRecommendation]
    summary: EDLSummary


def _now_iso() -> str:
    """Return current UTC time in ISO 8601 format."""
    from datetime import timezone
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso_timestamp(ts: str) -> datetime:
    """Parse ISO 8601 timestamp string to timezone-aware datetime."""
    from datetime import timezone
    # Handle Z suffix
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    return datetime.fromisoformat(ts).replace(tzinfo=timezone.utc)


def _validate_required_field(doc: dict, field: str, field_type: type) -> tuple[bool, str | None]:
    """Validate a required field exists and has correct type."""
    if field not in doc:
        return False, f"Missing required field: {field}"
    if not isinstance(doc[field], field_type):
        return False, f"Field '{field}' must be type {field_type.__name__}, got {type(doc[field]).__name__}"
    return True, None


def _validate_string_field(doc: dict, field: str, allow_empty: bool = False) -> tuple[bool, str | None]:
    """Validate a string field."""
    valid, error = _validate_required_field(doc, field, str)
    if not valid:
        return valid, error
    if not allow_empty and not doc[field].strip():
        return False, f"Field '{field}' must not be empty"
    return True, None


def _validate_positive_float(doc: dict, field: str, allow_zero: bool = True) -> tuple[bool, str | None]:
    """Validate a positive float field."""
    valid, error = _validate_required_field(doc, field, (int, float))
    if not valid:
        return valid, error
    value = float(doc[field])
    if allow_zero:
        if value < 0:
            return False, f"Field '{field}' must be non-negative, got {value}"
    else:
        if value <= 0:
            return False, f"Field '{field}' must be positive, got {value}"
    return True, None


def validate_edl_recommendation(rec: dict) -> tuple[bool, str | None]:
    """Validate a single EDL recommendation."""
    required_fields = [
        ("id", str),
        ("type", str),
        ("classification", str),
        ("start", (int, float)),
        ("end", (int, float)),
        ("duration", (int, float)),
        ("confidence", (int, float)),
        ("reason", str),
        ("transcript_context_before", str),
        ("transcript_context_after", str),
        ("risk", str),
        ("uncertainty", str),
        ("review_status", str),
    ]

    for field_name, field_type in required_fields:
        if field_name not in rec:
            return False, f"Recommendation missing required field: {field_name}"
        if not isinstance(rec[field_name], field_type):
            return False, f"Recommendation field '{field_name}' must be {field_type}, got {type(rec[field_name]).__name__}"

    if rec["type"] not in VALID_RECOMMENDATION_TYPES:
        return False, f"Invalid recommendation type: {rec['type']}. Valid: {sorted(VALID_RECOMMENDATION_TYPES)}"

    if rec["classification"] not in VALID_CLASSIFICATIONS:
        return False, f"Invalid classification: {rec['classification']}. Valid: {sorted(VALID_CLASSIFICATIONS)}"

    if rec["review_status"] not in VALID_REVIEW_STATUSES:
        return False, f"Invalid review_status: {rec['review_status']}. Valid: {sorted(VALID_REVIEW_STATUSES)}"

    # Validate required text fields are not empty/whitespace
    for field_name in ("reason", "risk", "uncertainty"):
        if not rec[field_name].strip():
            return False, f"Recommendation field '{field_name}' must not be empty"

    start = float(rec["start"])
    end = float(rec["end"])
    duration = float(rec["duration"])
    confidence = float(rec["confidence"])

    if start < 0:
        return False, f"Recommendation start must be non-negative, got {start}"
    if end < 0:
        return False, f"Recommendation end must be non-negative, got {end}"
    if end < start:
        return False, f"Recommendation end ({end}) must be >= start ({start})"
    if duration < 0:
        return False, f"Recommendation duration must be non-negative, got {duration}"
    if abs(duration - (end - start)) > 0.01:
        return False, f"Recommendation duration ({duration}) inconsistent with end-start ({end - start})"
    if not (0.0 <= confidence <= 1.0):
        return False, f"Recommendation confidence must be 0.0-1.0, got {confidence}"

    # Optional additive boundary-refinement fields (Phase 5.5). They are not
    # required, so existing EDL documents load without migration. When
    # present they must be well-formed and consistent.
    if ("refined_start" in rec) != ("refined_end" in rec):
        return False, "Recommendation refined_start and refined_end must both be present"
    if "refinement_applied" in rec and not isinstance(rec["refinement_applied"], bool):
        return False, "Recommendation field 'refinement_applied' must be a boolean"
    if "refinement_reason" in rec and not isinstance(rec["refinement_reason"], str):
        return False, "Recommendation field 'refinement_reason' must be a string"

    if rec.get("refined_start") is not None and rec.get("refined_end") is not None:
        refined_start = float(rec["refined_start"])
        refined_end = float(rec["refined_end"])
        if not (math.isfinite(refined_start) and math.isfinite(refined_end)):
            return False, "Refined boundaries must be finite"
        if refined_start < 0:
            return False, f"Refined start must be non-negative, got {refined_start}"
        if refined_end < 0:
            return False, f"Refined end must be non-negative, got {refined_end}"
        if refined_start > refined_end:
            return False, f"Refined end ({refined_end}) must be >= refined start ({refined_start})"

    return True, None


def validate_edl_document(doc: dict) -> tuple[bool, str | None]:
    """Validate an EDL document structure.

    Returns (is_valid, error_message).
    """
    if not isinstance(doc, dict):
        return False, "EDL document must be a dictionary"

    valid, error = _validate_string_field(doc, "schema_version")
    if not valid:
        return False, error
    if doc["schema_version"] != EDL_SCHEMA_VERSION:
        return False, f"Unsupported schema version: {doc['schema_version']}. Expected: {EDL_SCHEMA_VERSION}"

    valid, error = _validate_string_field(doc, "job_id")
    if not valid:
        return False, error

    valid, error = _validate_string_field(doc, "source_video")
    if not valid:
        return False, error

    valid, error = _validate_positive_float(doc, "source_duration", allow_zero=False)
    if not valid:
        return False, error

    source_duration = float(doc["source_duration"])

    valid, error = _validate_required_field(doc, "created_at", str)
    if not valid:
        return False, error
    try:
        created_dt = _parse_iso_timestamp(doc["created_at"])
    except ValueError:
        return False, "created_at must be valid ISO 8601 timestamp"

    valid, error = _validate_required_field(doc, "updated_at", str)
    if not valid:
        return False, error
    try:
        updated_dt = _parse_iso_timestamp(doc["updated_at"])
    except ValueError:
        return False, "updated_at must be valid ISO 8601 timestamp"

    # Validate updated_at does not precede created_at
    if updated_dt < created_dt:
        return False, "updated_at must not precede created_at"

    if "recommendations" not in doc:
        return False, "Missing required field: recommendations"
    if not isinstance(doc["recommendations"], list):
        return False, "recommendations must be a list"

    if "summary" not in doc:
        return False, "Missing required field: summary"
    if not isinstance(doc["summary"], dict):
        return False, "summary must be a dictionary"

    seen_ids = set()
    for i, rec in enumerate(doc["recommendations"]):
        if not isinstance(rec, dict):
            return False, f"Recommendation {i} must be a dictionary"
        valid, error = validate_edl_recommendation(rec)
        if not valid:
            return False, f"Recommendation {i}: {error}"

        rec_id = rec["id"]
        if rec_id in seen_ids:
            return False, f"Duplicate recommendation ID: {rec_id}"
        seen_ids.add(rec_id)

        end = float(rec["end"])
        if end > source_duration + 0.01:
            return False, f"Recommendation {rec_id} end ({end}) exceeds source duration ({source_duration})"

    return True, None


def convert_recommendation(rec: Any) -> EDLRecommendation:
    """Convert a Phase 3.1 Recommendation to EDLRecommendation."""
    if hasattr(rec, "__dataclass_fields__"):
        rec_dict = asdict(rec)
    elif isinstance(rec, dict):
        rec_dict = rec
    else:
        raise TypeError(f"Cannot convert {type(rec)} to EDLRecommendation")

    return EDLRecommendation(
        id=rec_dict["id"],
        type=rec_dict["type"],
        classification=rec_dict["classification"],
        start=float(rec_dict["start"]),
        end=float(rec_dict["end"]),
        duration=float(rec_dict["duration"]),
        confidence=float(rec_dict["confidence"]),
        reason=rec_dict["reason"],
        transcript_context_before=rec_dict["transcript_context_before"],
        transcript_context_after=rec_dict["transcript_context_after"],
        risk=rec_dict["risk"],
        uncertainty=rec_dict["uncertainty"],
        review_status=rec_dict.get("review_status", "pending"),
        protected=bool(rec_dict.get("protected", False)),
        refined_start=rec_dict.get("refined_start"),
        refined_end=rec_dict.get("refined_end"),
        refinement_applied=bool(rec_dict.get("refinement_applied", False)),
        refinement_reason=rec_dict.get("refinement_reason", ""),
    )


def generate_summary(recommendations: list[EDLRecommendation]) -> EDLSummary:
    """Generate summary statistics from recommendations."""
    by_classification: dict[str, int] = {}
    by_review_status: dict[str, int] = {}
    total_proposed = 0.0
    total_potentially_removable = 0.0

    for rec in recommendations:
        by_classification[rec.classification] = by_classification.get(rec.classification, 0) + 1
        by_review_status[rec.review_status] = by_review_status.get(rec.review_status, 0) + 1

        total_proposed += rec.duration

        if rec.classification in ("potentially_removable", "long_silence"):
            total_potentially_removable += rec.duration

    return EDLSummary(
        total_recommendations=len(recommendations),
        by_classification=by_classification,
        by_review_status=by_review_status,
        total_proposed_duration=round(total_proposed, 2),
        total_potentially_removable_duration=round(total_potentially_removable, 2),
    )


def build_edl_document(
    job_id: str,
    source_video: str,
    source_duration: float,
    recommendations: list[Any],
    created_at: str | None = None,
    updated_at: str | None = None,
) -> EDLDocument:
    """Build a complete EDL document from recommendations."""
    now = _now_iso()
    edl_recs = [convert_recommendation(r) for r in recommendations]
    summary = generate_summary(edl_recs)

    return EDLDocument(
        schema_version=EDL_SCHEMA_VERSION,
        job_id=job_id,
        source_video=source_video,
        source_duration=float(source_duration),
        created_at=created_at or now,
        updated_at=updated_at or now,
        recommendations=edl_recs,
        summary=summary,
    )


def edl_document_to_dict(doc: EDLDocument) -> dict:
    """Convert EDLDocument to dictionary for JSON serialization."""
    return {
        "schema_version": doc.schema_version,
        "job_id": doc.job_id,
        "source_video": doc.source_video,
        "source_duration": doc.source_duration,
        "created_at": doc.created_at,
        "updated_at": doc.updated_at,
        "recommendations": [asdict(r) for r in doc.recommendations],
        "summary": asdict(doc.summary),
    }


def _validate_summary_consistency(recommendations: list[EDLRecommendation], stored_summary: dict) -> tuple[bool, str | None]:
    """Validate that stored summary matches regenerated summary from recommendations."""
    regenerated = generate_summary(recommendations)

    # Compare total_recommendations
    if stored_summary.get("total_recommendations") != regenerated.total_recommendations:
        return False, f"Summary total_recommendations mismatch: stored={stored_summary.get('total_recommendations')}, computed={regenerated.total_recommendations}"

    # Compare by_classification
    stored_by_class = stored_summary.get("by_classification", {})
    if stored_by_class != regenerated.by_classification:
        return False, f"Summary by_classification mismatch: stored={stored_by_class}, computed={regenerated.by_classification}"

    # Compare by_review_status
    stored_by_status = stored_summary.get("by_review_status", {})
    if stored_by_status != regenerated.by_review_status:
        return False, f"Summary by_review_status mismatch: stored={stored_by_status}, computed={regenerated.by_review_status}"

    # Compare total_proposed_duration (allow small floating-point difference)
    stored_proposed = stored_summary.get("total_proposed_duration", 0.0)
    if abs(stored_proposed - regenerated.total_proposed_duration) > 0.01:
        return False, f"Summary total_proposed_duration mismatch: stored={stored_proposed}, computed={regenerated.total_proposed_duration}"

    # Compare total_potentially_removable_duration
    stored_removable = stored_summary.get("total_potentially_removable_duration", 0.0)
    if abs(stored_removable - regenerated.total_potentially_removable_duration) > 0.01:
        return False, f"Summary total_potentially_removable_duration mismatch: stored={stored_removable}, computed={regenerated.total_potentially_removable_duration}"

    return True, None


def edl_document_from_dict(data: dict) -> EDLDocument:
    """Create EDLDocument from dictionary (after validation)."""
    valid, error = validate_edl_document(data)
    if not valid:
        raise ValueError(f"Invalid EDL document: {error}")

    recommendations = [EDLRecommendation(**r) for r in data["recommendations"]]

    # Validate summary consistency
    valid, error = _validate_summary_consistency(recommendations, data["summary"])
    if not valid:
        raise ValueError(f"Invalid EDL document: {error}")

    summary = EDLSummary(**data["summary"])

    return EDLDocument(
        schema_version=data["schema_version"],
        job_id=data["job_id"],
        source_video=data["source_video"],
        source_duration=data["source_duration"],
        created_at=data["created_at"],
        updated_at=data["updated_at"],
        recommendations=recommendations,
        summary=summary,
    )


def get_edl_path(job_dir: Path | str) -> Path:
    """Get the EDL file path for a job directory."""
    job_dir = Path(job_dir)
    return job_dir / "edl.json"


def save_edl(edl_doc: EDLDocument, job_dir: Path | str) -> Path:
    """Save EDL document to job directory using atomic write.

    Args:
        edl_doc: EDLDocument to save
        job_dir: Job directory path (PROCESSING/<job_id>/)

    Returns:
        Path to saved EDL file

    Raises:
        OSError: If write fails
    """
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)

    edl_path = get_edl_path(job_dir)
    # Use unique temp filename to avoid conflicts and enable safe concurrent writes
    temp_path = edl_path.with_suffix(f".tmp.{uuid.uuid4().hex[:8]}")

    data = edl_document_to_dict(edl_doc)

    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())

        # os.replace is atomic on both Windows (10+) and POSIX
        # It replaces the destination without needing to unlink first
        temp_path.replace(edl_path)

        logger.info("Saved EDL to %s", edl_path)
        return edl_path

    except Exception as e:
        # Clean up temp file on any failure
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        logger.error("Failed to save EDL: %s", e)
        raise


def load_edl(job_dir: Path | str) -> EDLDocument:
    """Load and validate EDL document from job directory.

    Args:
        job_dir: Job directory path (PROCESSING/<job_id>/)

    Returns:
        Validated EDLDocument

    Raises:
        FileNotFoundError: If EDL file doesn't exist
        ValueError: If EDL is invalid or unsupported schema version
        json.JSONDecodeError: If JSON is malformed
    """
    edl_path = get_edl_path(job_dir)

    if not edl_path.exists():
        raise FileNotFoundError(f"EDL file not found: {edl_path}")

    try:
        with open(edl_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        logger.error("Failed to parse EDL JSON: %s", e)
        raise

    try:
        return edl_document_from_dict(data)
    except ValueError as e:
        logger.error("EDL validation failed: %s", e)
        raise


def _supersede_protected_removals(merged, protected_intervals):
    """Neutralize removal eligibility of stale reviewed recs superseded by protection.

    A previously accepted/modified potentially_removable/long_silence
    recommendation that overlaps a protection-downgraded recommendation is
    reclassified to review_worthy and flagged protected, while preserving its
    review_status as a record of the human decision. It will no longer be
    emitted as a removal segment by the edit-plan compiler.
    """
    final = []
    for rec in merged:
        if (
            rec.review_status in REMOVAL_ELIGIBLE_REVIEW_STATUSES
            and rec.classification in REMOVAL_ELIGIBLE_CLASSIFICATIONS
            and not rec.protected
        ):
            superseded = any(
                not (rec.end <= ps or rec.start >= pe)
                for ps, pe in protected_intervals
            )
            if superseded:
                rec = EDLRecommendation(
                    id=rec.id,
                    type=rec.type,
                    classification="review_worthy",
                    start=rec.start,
                    end=rec.end,
                    duration=round(rec.end - rec.start, 6),
                    confidence=rec.confidence,
                    reason=(rec.reason.rstrip() + " [Superseded by pause protection]"),
                    transcript_context_before=rec.transcript_context_before,
                    transcript_context_after=rec.transcript_context_after,
                    risk=(
                        "High - pause protection now applies; not removal-eligible"
                    ),
                    uncertainty=rec.uncertainty,
                    review_status=rec.review_status,
                    protected=True,
                )
        final.append(rec)
    return final


def merge_edl_documents(existing: EDLDocument, incoming: EDLDocument) -> EDLDocument:
    """Merge a newly generated EDL into an existing one, preserving reviewed decisions.

    Matching is by recommendation ID. Reviewed (accepted/rejected/modified)
    recommendations from the existing EDL are preserved in full, including
    human-modified fields. Pending recommendations are replaced with the
    incoming (freshly generated) data. New IDs are added as-is.

    Removed recommendation IDs that were previously reviewed are retained so
    that human decisions are not silently discarded. Pending removed IDs are
    dropped. No new review statuses or schema fields are introduced.
    """
    reviewed_statuses = {"accepted", "rejected", "modified"}
    existing_by_id = {r.id: r for r in existing.recommendations}
    incoming_ids = {r.id for r in incoming.recommendations}

    merged: list[EDLRecommendation] = []
    for rec in incoming.recommendations:
        old = existing_by_id.get(rec.id)
        if old is not None and old.review_status in reviewed_statuses:
            merged.append(old)
        else:
            merged.append(rec)

    for old in existing.recommendations:
        if old.id not in incoming_ids and old.review_status in reviewed_statuses:
            merged.append(old)

    # Phase 5.4 merge safety: a previously accepted/modified
    # potentially_removable/long_silence recommendation that is now covered by
    # a protection-downgraded recommendation must not remain removal-eligible.
    # This prevents a stale accepted decision (generated before protection was
    # enabled) from bypassing newly applied protection through the edit plan.
    protected_intervals = [
        (r.start, r.end) for r in merged if r.protected
    ]
    if protected_intervals:
        merged = _supersede_protected_removals(merged, protected_intervals)

    summary = generate_summary(merged)

    return EDLDocument(
        schema_version=incoming.schema_version,
        job_id=incoming.job_id,
        source_video=incoming.source_video,
        source_duration=incoming.source_duration,
        created_at=existing.created_at,
        updated_at=_now_iso(),
        recommendations=merged,
        summary=summary,
    )


def update_edl_recommendation_status(
    job_dir: Path | str,
    recommendation_id: str,
    new_status: str,
) -> EDLDocument:
    """Update a single recommendation's review status in the EDL.

    Args:
        job_dir: Job directory path
        recommendation_id: ID of recommendation to update
        new_status: New review_status value

    Returns:
        Updated EDLDocument (also saved to disk)
    """
    if new_status not in VALID_REVIEW_STATUSES:
        raise ValueError(f"Invalid review_status: {new_status}. Valid: {sorted(VALID_REVIEW_STATUSES)}")

    edl_doc = load_edl(job_dir)

    found = False
    for rec in edl_doc.recommendations:
        if rec.id == recommendation_id:
            rec.review_status = new_status
            found = True
            break

    if not found:
        raise ValueError(f"Recommendation not found: {recommendation_id}")

    edl_doc.updated_at = _now_iso()
    edl_doc.summary = generate_summary(edl_doc.recommendations)

    save_edl(edl_doc, job_dir)
    return edl_doc


def update_edl_recommendation(job_dir, recommendation_id, updates):
    """Update editable fields of a recommendation and persist safely."""
    edl_doc = load_edl(job_dir)
    target = None
    for rec in edl_doc.recommendations:
        if rec.id == recommendation_id:
            target = rec
            break
    if target is None:
        raise ValueError("Recommendation not found: " + recommendation_id)

    if "start" in updates or "end" in updates:
        # Manually edited boundaries override automated refinement: refined
        # bounds are cleared so the plan uses the human-edited boundaries and
        # automated refinement never overwrites them.
        target.refinement_applied = False
        target.refined_start = None
        target.refined_end = None
        target.refinement_reason = ""

    if "classification" in updates:
        target.classification = updates["classification"]
    if "start" in updates:
        target.start = float(updates["start"])
    if "end" in updates:
        target.end = float(updates["end"])
    if "confidence" in updates:
        target.confidence = float(updates["confidence"])
    if "reason" in updates:
        target.reason = updates["reason"]
    if "transcript_context_before" in updates:
        target.transcript_context_before = updates["transcript_context_before"]
    if "transcript_context_after" in updates:
        target.transcript_context_after = updates["transcript_context_after"]
    if "risk" in updates:
        target.risk = updates["risk"]
    if "uncertainty" in updates:
        target.uncertainty = updates["uncertainty"]

    target.duration = round(target.end - target.start, 6)

    valid, error = validate_edl_recommendation(asdict(target))
    if not valid:
        raise ValueError(error)

    target.review_status = "modified"

    edl_doc.updated_at = _now_iso()
    edl_doc.summary = generate_summary(edl_doc.recommendations)

    valid, error = validate_edl_document(edl_document_to_dict(edl_doc))
    if not valid:
        raise ValueError(error)

    save_edl(edl_doc, job_dir)
    return edl_doc


# --- Phase 3.5: EDL Edit-Plan Compiler (read-only, planning only) ---

# A recommendation is eligible for removal only when BOTH its review status
# and its classification are in these sets. Confidence is never used to infer
# approval.
REMOVAL_ELIGIBLE_REVIEW_STATUSES = frozenset({"accepted", "modified"})
REMOVAL_ELIGIBLE_CLASSIFICATIONS = frozenset({"potentially_removable", "long_silence"})

# Rounding used for emitted segment boundaries/durations (seconds).
_PLAN_PRECISION = 6


@dataclass
class EditSegment:
    """A single time segment (seconds) within the source video."""
    start: float
    end: float
    duration: float


@dataclass
class EditPlan:
    """Deterministic, read-only edit plan derived from a reviewed EDL.

    This is a planning artifact only. It never cuts, renders, or modifies
    any media or EDL data.
    """
    job_id: str
    source_video: str
    source_duration: float
    removals: list[EditSegment]
    keeps: list[EditSegment]
    removed_duration: float
    kept_duration: float
    removal_count: int
    review_complete: bool
    min_keep_duration: float = 0.0
    keep_violations: list = field(default_factory=list)


def _make_segment(start: float, end: float) -> EditSegment:
    """Build a normalized EditSegment with rounded, consistent values."""
    start = round(float(start), _PLAN_PRECISION)
    end = round(float(end), _PLAN_PRECISION)
    duration = round(end - start, _PLAN_PRECISION)
    return EditSegment(start=start, end=end, duration=duration)


def _eligible_removal_intervals(edl_doc: EDLDocument) -> list[tuple[float, float]]:
    """Return clamped, valid (start, end) intervals eligible for removal.

    Only recommendations whose review_status is accepted/modified AND whose
    classification is potentially_removable/long_silence are considered.
    Protected, rejected, pending, and otherwise ineligible recommendations are
    excluded. When a recommendation has valid refined boundaries
    (``refinement_applied`` with well-formed ``refined_start``/``refined_end``)
    those are used; otherwise the original boundaries are used. Original
    boundaries remain on the recommendation for auditing and review.
    Invalid, non-finite, zero-length, or negative-length intervals are
    dropped. Boundaries are clamped to [0, source_duration]. The original
    EDL recommendations are never mutated.
    """
    source_duration = float(edl_doc.source_duration)
    intervals: list[tuple[float, float]] = []

    for rec in edl_doc.recommendations:
        if rec.review_status not in REMOVAL_ELIGIBLE_REVIEW_STATUSES:
            continue
        if rec.classification not in REMOVAL_ELIGIBLE_CLASSIFICATIONS:
            continue
        if rec.protected:
            # A protection-downgraded pause must never be removal-eligible,
            # even if a human previously accepted it.
            continue

        start = float(rec.start)
        end = float(rec.end)

        # Phase 5.5: use refined boundaries when refinement was applied and
        # the refined bounds are valid. Original boundaries remain available
        # on the recommendation for auditing and review.
        if rec.refinement_applied:
            refined_start = rec.refined_start
            refined_end = rec.refined_end
            if (
                refined_start is not None
                and refined_end is not None
                and math.isfinite(refined_start)
                and math.isfinite(refined_end)
                and 0.0 <= refined_start <= refined_end
            ):
                start, end = refined_start, refined_end

        if not (math.isfinite(start) and math.isfinite(end)):
            continue

        # Clamp to the source interval.
        if source_duration > 0:
            start = max(0.0, min(start, source_duration))
            end = max(0.0, min(end, source_duration))
        else:
            # Non-positive source duration: nothing can be safely removed.
            continue

        if end <= start:
            # Zero-length or negative-length after clamping/validation.
            continue

        intervals.append((start, end))

    return intervals


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sort intervals chronologically and merge overlapping/adjacent ones."""
    if not intervals:
        return []

    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[list[float]] = [list(ordered[0])]

    for start, end in ordered[1:]:
        last = merged[-1]
        # Merge when overlapping OR exactly adjacent (next.start == last.end),
        # which is mathematically safe: removing [a,b] and [b,c] == [a,c].
        if start <= last[1]:
            if end > last[1]:
                last[1] = end
        else:
            merged.append([start, end])

    return [(pair[0], pair[1]) for pair in merged]


def _complement_segments(
    removals: list[tuple[float, float]], source_duration: float
) -> list[tuple[float, float]]:
    """Return the keep segments that complement removals in [0, source_duration]."""
    if source_duration <= 0:
        return []

    keeps: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in removals:
        if start > cursor:
            keeps.append((cursor, start))
        cursor = max(cursor, end)

    if cursor < source_duration:
        keeps.append((cursor, source_duration))

    return keeps


def build_edit_plan(edl_doc: EDLDocument, min_keep_duration: float = 0.0) -> EditPlan:
    """Compile a deterministic, read-only edit plan from an EDL document.

    The plan lists removal segments (from accepted/modified recommendations
    classified as potentially_removable or long_silence), the complementary
    keep segments, duration totals, and whether review is complete (no
    pending recommendations remain).

    Phase 5.5: removal segments use refined boundaries when refinement was
    applied, is valid, and applicable; original boundaries are used
    otherwise. The minimum keep-segment duration is evaluated globally
    against the complete set of merged removal intervals: any keep segment
    shorter than ``min_keep_duration`` is reported in ``keep_violations``
    without silently altering the plan or discarding human decisions.

    This function performs no I/O and does not mutate ``edl_doc``.
    """
    source_duration = float(edl_doc.source_duration)
    min_keep_duration = max(0.0, float(min_keep_duration))

    raw_intervals = _eligible_removal_intervals(edl_doc)
    merged = _merge_intervals(raw_intervals)

    removals = [_make_segment(start, end) for start, end in merged]
    keep_intervals = _complement_segments(merged, source_duration)
    keeps = [_make_segment(start, end) for start, end in keep_intervals]

    # Minimum keep-segment evaluation (global, against the complete removal
    # set). Tiny keep segments are reported but never silently removed or
    # merged, so human decisions are preserved and no arbitrary removal
    # behavior is introduced.
    keep_violations: list = []
    if min_keep_duration > 0:
        for seg in keeps:
            if seg.duration < min_keep_duration:
                keep_violations.append(
                    {
                        "start": seg.start,
                        "end": seg.end,
                        "duration": seg.duration,
                    }
                )

    removed_duration = round(sum(seg.duration for seg in removals), _PLAN_PRECISION)
    kept_duration = round(sum(seg.duration for seg in keeps), _PLAN_PRECISION)

    review_complete = not any(
        rec.review_status == "pending" for rec in edl_doc.recommendations
    )

    return EditPlan(
        job_id=edl_doc.job_id,
        source_video=edl_doc.source_video,
        source_duration=source_duration,
        removals=removals,
        keeps=keeps,
        removed_duration=removed_duration,
        kept_duration=kept_duration,
        removal_count=len(removals),
        review_complete=review_complete,
        min_keep_duration=min_keep_duration,
        keep_violations=keep_violations,
    )
