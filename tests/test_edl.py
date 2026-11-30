"""Tests for Phase 3 Milestone 3.2 - EDL (Edit Decision List) System.

Tests the EDL document structure, validation, summary generation,
and persistence.
"""

import json
import os
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from edl import (
    EDL_SCHEMA_VERSION,
    VALID_CLASSIFICATIONS,
    VALID_RECOMMENDATION_TYPES,
    VALID_REVIEW_STATUSES,
    EDLRecommendation,
    EDLSummary,
    EDLDocument,
    validate_edl_recommendation,
    validate_edl_document,
    convert_recommendation,
    generate_summary,
    build_edl_document,
    merge_edl_documents,
    edl_document_to_dict,
    edl_document_from_dict,
    get_edl_path,
    save_edl,
    load_edl,
    update_edl_recommendation_status,
    update_edl_recommendation,
    build_edit_plan,
    EditPlan,
    EditSegment,
)


def make_sample_recommendation(
    rec_id: str = "rec_test123",
    rec_type: str = "pause_analysis",
    classification: str = "potentially_removable",
    start: float = 2.0,
    end: float = 5.0,
    confidence: float = 0.75,
    review_status: str = "pending",
) -> EDLRecommendation:
    """Create a sample recommendation for testing."""
    return EDLRecommendation(
        id=rec_id,
        type=rec_type,
        classification=classification,
        start=start,
        end=end,
        duration=end - start,
        confidence=confidence,
        reason="Test recommendation",
        transcript_context_before="Before context",
        transcript_context_after="After context",
        risk="Low",
        uncertainty="None",
        review_status=review_status,
    )


def make_sample_edl_dict(
    job_id: str = "test-job",
    source_video: str = "test.mp4",
    source_duration: float = 30.0,
    recommendations: list[dict] | None = None,
    created_at: str = "2026-01-01T00:00:00Z",
    updated_at: str = "2026-01-01T00:00:00Z",
) -> dict:
    """Create a sample EDL document dictionary for testing."""
    if recommendations is None:
        recommendations = [asdict(make_sample_recommendation())]

    return {
        "schema_version": EDL_SCHEMA_VERSION,
        "job_id": job_id,
        "source_video": source_video,
        "source_duration": source_duration,
        "created_at": created_at,
        "updated_at": updated_at,
        "recommendations": recommendations,
        "summary": {
            "total_recommendations": len(recommendations),
            "by_classification": {"potentially_removable": len(recommendations)},
            "by_review_status": {"pending": len(recommendations)},
            "total_proposed_duration": sum(r["duration"] for r in recommendations),
            "total_potentially_removable_duration": sum(
                r["duration"] for r in recommendations if r["classification"] in ("potentially_removable", "long_silence")
            ),
        },
    }


def make_valid_transcript(
    segments: list[dict] | None = None,
    success: bool = True,
    duration: float = 30.0,
    error: str | None = None,
) -> dict:
    """Create a valid transcript dict for testing (copied from test_phase3.py)."""
    if segments is None:
        segments = [
            {"start": 0.0, "end": 2.0, "text": "Hello world.", "words": []},
            {"start": 3.0, "end": 5.0, "text": "This is a test.", "words": []},
        ]
    return {
        "job_id": "test-job",
        "source_audio": "test.wav",
        "model": "base",
        "device": "cpu",
        "language": "en",
        "language_probability": 0.99,
        "duration": duration,
        "segments": segments,
        "word_count": sum(len(s.get("words", [])) for s in segments) if isinstance(segments, list) else 0,
        "segment_count": len(segments) if isinstance(segments, list) else 0,
        "success": success,
        "error": error,
    }


def make_valid_silence(
    intervals: list[dict] | None = None,
    success: bool = True,
    error: str | None = None,
) -> dict:
    """Create a valid silence dict for testing (copied from test_phase3.py)."""
    if intervals is None:
        intervals = [
            {"start": 2.0, "end": 4.0, "duration": 2.0},
        ]
    fixed_intervals = []
    for i in intervals:
        if isinstance(i, dict):
            fixed = dict(i)
            if "duration" not in fixed and "start" in fixed and "end" in fixed:
                fixed["duration"] = fixed["end"] - fixed["start"]
            fixed_intervals.append(fixed)
    return {
        "job_id": "test-job",
        "audio_path": "test.wav",
        "noise_threshold": -30.0,
        "min_silence_duration": 1.0,
        "silence_intervals": fixed_intervals,
        "total_silence_duration": sum(i.get("duration", 0) for i in fixed_intervals),
        "silence_count": len(fixed_intervals),
        "success": success,
        "error": error,
    }


class TestEDLConstants(unittest.TestCase):
    """Tests for EDL constants."""

    def test_schema_version_defined(self):
        self.assertEqual(EDL_SCHEMA_VERSION, "1.0")

    def test_valid_classifications(self):
        self.assertEqual(
            VALID_CLASSIFICATIONS,
            frozenset({"natural_pause", "review_worthy", "potentially_removable", "long_silence", "uncertain"}),
        )

    def test_valid_recommendation_types(self):
        self.assertEqual(
            VALID_RECOMMENDATION_TYPES,
            frozenset({
                "pause_analysis", "speech_gap_analysis", "filler_word", "repetition",
            }),
        )

    def test_valid_review_statuses(self):
        self.assertEqual(
            VALID_REVIEW_STATUSES,
            frozenset({"pending", "accepted", "rejected", "modified"}),
        )


class TestValidateEDLRecommendation(unittest.TestCase):
    """Tests for EDL recommendation validation."""

    def test_valid_recommendation(self):
        rec = asdict(make_sample_recommendation())
        valid, error = validate_edl_recommendation(rec)
        self.assertTrue(valid)
        self.assertIsNone(error)

    def test_missing_id(self):
        rec = asdict(make_sample_recommendation())
        del rec["id"]
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("id", error)

    def test_invalid_type(self):
        rec = asdict(make_sample_recommendation())
        rec["type"] = "invalid_type"
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("type", error)

    def test_invalid_classification(self):
        rec = asdict(make_sample_recommendation())
        rec["classification"] = "invalid_class"
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("classification", error)

    def test_invalid_review_status(self):
        rec = asdict(make_sample_recommendation())
        rec["review_status"] = "invalid_status"
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("review_status", error)

    def test_negative_start(self):
        rec = asdict(make_sample_recommendation(start=-1.0))
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("start", error)

    def test_negative_end(self):
        rec = asdict(make_sample_recommendation(end=-1.0))
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("end", error)

    def test_reversed_timestamps(self):
        rec = asdict(make_sample_recommendation(start=5.0, end=2.0))
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("end", error)

    def test_negative_duration(self):
        """Negative duration (end < start) fails validation."""
        rec = asdict(make_sample_recommendation(start=5.0, end=2.0))
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("end", error)

    def test_duration_inconsistent(self):
        """Duration inconsistent with end-start fails validation."""
        rec = asdict(make_sample_recommendation(start=2.0, end=5.0))
        rec["duration"] = 10.0  # Override to be inconsistent
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("inconsistent", error)

    def test_confidence_out_of_range_high(self):
        rec = asdict(make_sample_recommendation(confidence=1.5))
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("confidence", error)

    def test_confidence_out_of_range_low(self):
        rec = asdict(make_sample_recommendation(confidence=-0.1))
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("confidence", error)

    def test_confidence_zero_valid(self):
        rec = asdict(make_sample_recommendation(confidence=0.0))
        valid, error = validate_edl_recommendation(rec)
        self.assertTrue(valid)

    def test_confidence_one_valid(self):
        rec = asdict(make_sample_recommendation(confidence=1.0))
        valid, error = validate_edl_recommendation(rec)
        self.assertTrue(valid)

    def test_empty_reason_invalid(self):
        """Empty reason fails validation."""
        rec = asdict(make_sample_recommendation())
        rec["reason"] = ""
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("reason", error)

    def test_whitespace_reason_invalid(self):
        """Whitespace-only reason fails validation."""
        rec = asdict(make_sample_recommendation())
        rec["reason"] = "   "
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("reason", error)

    def test_empty_risk_invalid(self):
        """Empty risk fails validation."""
        rec = asdict(make_sample_recommendation())
        rec["risk"] = ""
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("risk", error)

    def test_empty_uncertainty_invalid(self):
        """Empty uncertainty fails validation."""
        rec = asdict(make_sample_recommendation())
        rec["uncertainty"] = ""
        valid, error = validate_edl_recommendation(rec)
        self.assertFalse(valid)
        self.assertIn("uncertainty", error)

    def test_context_fields_can_be_empty(self):
        """transcript_context_before and after can be empty (Phase 3.1 compatibility)."""
        rec = asdict(make_sample_recommendation())
        rec["transcript_context_before"] = ""
        rec["transcript_context_after"] = ""
        valid, error = validate_edl_recommendation(rec)
        self.assertTrue(valid)


class TestValidateEDLDocument(unittest.TestCase):
    """Tests for EDL document validation."""

    def test_valid_document(self):
        doc = make_sample_edl_dict()
        valid, error = validate_edl_document(doc)
        self.assertTrue(valid)
        self.assertIsNone(error)

    def test_not_a_dict(self):
        valid, error = validate_edl_document("not a dict")
        self.assertFalse(valid)
        self.assertIn("dictionary", error)

    def test_missing_schema_version(self):
        doc = make_sample_edl_dict()
        del doc["schema_version"]
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("schema_version", error)

    def test_invalid_schema_version(self):
        doc = make_sample_edl_dict()
        doc["schema_version"] = "2.0"
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("Unsupported schema version", error)

    def test_missing_job_id(self):
        doc = make_sample_edl_dict()
        del doc["job_id"]
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("job_id", error)

    def test_empty_job_id(self):
        doc = make_sample_edl_dict(job_id="")
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("empty", error)

    def test_missing_source_video(self):
        doc = make_sample_edl_dict()
        del doc["source_video"]
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("source_video", error)

    def test_missing_source_duration(self):
        doc = make_sample_edl_dict()
        del doc["source_duration"]
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("source_duration", error)

    def test_zero_source_duration(self):
        doc = make_sample_edl_dict(source_duration=0)
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("positive", error)

    def test_negative_source_duration(self):
        doc = make_sample_edl_dict(source_duration=-1.0)
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("positive", error)

    def test_invalid_created_at(self):
        doc = make_sample_edl_dict()
        doc["created_at"] = "not a timestamp"
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("ISO 8601", error)

    def test_invalid_updated_at(self):
        doc = make_sample_edl_dict()
        doc["updated_at"] = "not a timestamp"
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("ISO 8601", error)

    def test_missing_recommendations(self):
        doc = make_sample_edl_dict()
        del doc["recommendations"]
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("recommendations", error)

    def test_recommendations_not_list(self):
        doc = make_sample_edl_dict()
        doc["recommendations"] = "not a list"
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("list", error)

    def test_missing_summary(self):
        doc = make_sample_edl_dict()
        del doc["summary"]
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("summary", error)

    def test_summary_not_dict(self):
        doc = make_sample_edl_dict()
        doc["summary"] = "not a dict"
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("dictionary", error)

    def test_duplicate_recommendation_ids(self):
        rec1 = asdict(make_sample_recommendation(rec_id="rec_duplicate"))
        rec2 = asdict(make_sample_recommendation(rec_id="rec_duplicate", start=5.0, end=7.0))
        doc = make_sample_edl_dict(recommendations=[rec1, rec2])
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("Duplicate recommendation ID", error)

    def test_recommendation_end_exceeds_source_duration(self):
        rec = asdict(make_sample_recommendation(end=35.0))
        doc = make_sample_edl_dict(source_duration=30.0, recommendations=[rec])
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("exceeds source duration", error)

    def test_recommendation_end_at_source_duration_valid(self):
        rec = asdict(make_sample_recommendation(end=30.0))
        doc = make_sample_edl_dict(source_duration=30.0, recommendations=[rec])
        valid, error = validate_edl_document(doc)
        self.assertTrue(valid)

    def test_empty_recommendations_list(self):
        doc = make_sample_edl_dict(recommendations=[])
        valid, error = validate_edl_document(doc)
        self.assertTrue(valid)

    def test_updated_at_before_created_at_invalid(self):
        """updated_at preceding created_at fails validation."""
        doc = make_sample_edl_dict(
            created_at="2026-01-01T12:00:00Z",
            updated_at="2026-01-01T10:00:00Z",
        )
        valid, error = validate_edl_document(doc)
        self.assertFalse(valid)
        self.assertIn("updated_at must not precede created_at", error)

    def test_updated_at_equals_created_at_valid(self):
        """updated_at equal to created_at is valid."""
        doc = make_sample_edl_dict(
            created_at="2026-01-01T12:00:00Z",
            updated_at="2026-01-01T12:00:00Z",
        )
        valid, error = validate_edl_document(doc)
        self.assertTrue(valid)

    def test_updated_at_after_created_at_valid(self):
        """updated_at after created_at is valid."""
        doc = make_sample_edl_dict(
            created_at="2026-01-01T10:00:00Z",
            updated_at="2026-01-01T12:00:00Z",
        )
        valid, error = validate_edl_document(doc)
        self.assertTrue(valid)


class TestConvertRecommendation(unittest.TestCase):
    """Tests for converting Phase 3.1 recommendations to EDL format."""

    def test_convert_from_dataclass(self):
        from editing_intelligence import Recommendation
        rec = Recommendation(
            id="rec_test",
            type="pause_analysis",
            classification="potentially_removable",
            start=2.0,
            end=5.0,
            duration=3.0,
            confidence=0.75,
            reason="Test",
            transcript_context_before="Before",
            transcript_context_after="After",
            risk="Low",
            uncertainty="None",
            review_status="pending",
        )
        edl_rec = convert_recommendation(rec)
        self.assertIsInstance(edl_rec, EDLRecommendation)
        self.assertEqual(edl_rec.id, "rec_test")
        self.assertEqual(edl_rec.classification, "potentially_removable")

    def test_convert_from_dict(self):
        rec_dict = {
            "id": "rec_test",
            "type": "speech_gap_analysis",
            "classification": "review_worthy",
            "start": 2.0,
            "end": 5.0,
            "duration": 3.0,
            "confidence": 0.5,
            "reason": "Test",
            "transcript_context_before": "Before",
            "transcript_context_after": "After",
            "risk": "Low",
            "uncertainty": "None",
            "review_status": "pending",
        }
        edl_rec = convert_recommendation(rec_dict)
        self.assertIsInstance(edl_rec, EDLRecommendation)
        self.assertEqual(edl_rec.type, "speech_gap_analysis")

    def test_convert_invalid_type_raises(self):
        with self.assertRaises(TypeError):
            convert_recommendation("not a recommendation")


class TestSummaryValidation(unittest.TestCase):
    """Tests for summary consistency validation in edl_document_from_dict."""

    def test_correct_summary_accepted(self):
        """Correct summary is accepted."""
        data = make_sample_edl_dict()
        doc = edl_document_from_dict(data)
        self.assertEqual(doc.summary.total_recommendations, 1)

    def test_incorrect_recommendation_count_rejected(self):
        """Incorrect total_recommendations rejected."""
        data = make_sample_edl_dict()
        data["summary"]["total_recommendations"] = 999
        with self.assertRaises(ValueError) as cm:
            edl_document_from_dict(data)
        self.assertIn("total_recommendations mismatch", str(cm.exception))

    def test_incorrect_classification_counts_rejected(self):
        """Incorrect by_classification rejected."""
        data = make_sample_edl_dict()
        data["summary"]["by_classification"] = {"potentially_removable": 5}
        with self.assertRaises(ValueError) as cm:
            edl_document_from_dict(data)
        self.assertIn("by_classification mismatch", str(cm.exception))

    def test_incorrect_review_status_counts_rejected(self):
        """Incorrect by_review_status rejected."""
        data = make_sample_edl_dict()
        data["summary"]["by_review_status"] = {"pending": 5}
        with self.assertRaises(ValueError) as cm:
            edl_document_from_dict(data)
        self.assertIn("by_review_status mismatch", str(cm.exception))

    def test_incorrect_proposed_duration_rejected(self):
        """Incorrect total_proposed_duration rejected."""
        data = make_sample_edl_dict()
        data["summary"]["total_proposed_duration"] = 999.0
        with self.assertRaises(ValueError) as cm:
            edl_document_from_dict(data)
        self.assertIn("total_proposed_duration mismatch", str(cm.exception))

    def test_incorrect_potentially_removable_duration_rejected(self):
        """Incorrect total_potentially_removable_duration rejected."""
        data = make_sample_edl_dict()
        data["summary"]["total_potentially_removable_duration"] = 999.0
        with self.assertRaises(ValueError) as cm:
            edl_document_from_dict(data)
        self.assertIn("total_potentially_removable_duration mismatch", str(cm.exception))

    def test_overlapping_recommendations_summary_unchanged(self):
        """Overlapping recommendations summary behavior unchanged."""
        recs = [
            make_sample_recommendation(rec_id="1", start=0.0, end=5.0, classification="potentially_removable"),
            make_sample_recommendation(rec_id="2", start=3.0, end=8.0, classification="potentially_removable"),
        ]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        data = edl_document_to_dict(doc)
        # Should load successfully with overlapping intervals summed
        loaded = edl_document_from_dict(data)
        self.assertEqual(loaded.summary.total_proposed_duration, 10.0)
        self.assertEqual(loaded.summary.total_potentially_removable_duration, 10.0)

    def test_summary_float_tolerance(self):
        """Small floating-point differences are tolerated in validation."""
        data = make_sample_edl_dict()
        # Add tiny difference within tolerance (0.01)
        data["summary"]["total_proposed_duration"] = 3.00001
        # Should still pass validation (tolerance is 0.01)
        doc = edl_document_from_dict(data)
        # Value is loaded as-is from the dict
        self.assertAlmostEqual(doc.summary.total_proposed_duration, 3.00001, places=4)


class TestTimestampValidation(unittest.TestCase):
    """Tests for timestamp logical validation."""

    def test_updated_at_before_created_at_rejected(self):
        """EDL with updated_at before created_at rejected on load."""
        data = make_sample_edl_dict(
            created_at="2026-01-01T12:00:00Z",
            updated_at="2026-01-01T10:00:00Z",
        )
        with self.assertRaises(ValueError) as cm:
            edl_document_from_dict(data)
        self.assertIn("updated_at must not precede created_at", str(cm.exception))

    def test_valid_timestamp_chronology(self):
        """Valid timestamp chronology accepted."""
        data = make_sample_edl_dict(
            created_at="2026-01-01T10:00:00Z",
            updated_at="2026-01-01T12:00:00Z",
        )
        doc = edl_document_from_dict(data)
        self.assertEqual(doc.created_at, "2026-01-01T10:00:00Z")
        self.assertEqual(doc.updated_at, "2026-01-01T12:00:00Z")


class TestGenerateSummary(unittest.TestCase):
    """Tests for summary generation."""

    def test_summary_counts(self):
        recs = [
            make_sample_recommendation(rec_id="1", classification="potentially_removable"),
            make_sample_recommendation(rec_id="2", classification="potentially_removable"),
            make_sample_recommendation(rec_id="3", classification="review_worthy"),
            make_sample_recommendation(rec_id="4", classification="natural_pause"),
        ]
        summary = generate_summary(recs)
        self.assertEqual(summary.total_recommendations, 4)
        self.assertEqual(summary.by_classification["potentially_removable"], 2)
        self.assertEqual(summary.by_classification["review_worthy"], 1)
        self.assertEqual(summary.by_classification["natural_pause"], 1)

    def test_summary_review_status(self):
        recs = [
            make_sample_recommendation(rec_id="1", review_status="pending"),
            make_sample_recommendation(rec_id="2", review_status="accepted"),
            make_sample_recommendation(rec_id="3", review_status="rejected"),
        ]
        summary = generate_summary(recs)
        self.assertEqual(summary.by_review_status["pending"], 1)
        self.assertEqual(summary.by_review_status["accepted"], 1)
        self.assertEqual(summary.by_review_status["rejected"], 1)

    def test_summary_durations(self):
        recs = [
            make_sample_recommendation(rec_id="1", start=0.0, end=2.0, classification="potentially_removable"),
            make_sample_recommendation(rec_id="2", start=5.0, end=8.0, classification="long_silence"),
            make_sample_recommendation(rec_id="3", start=10.0, end=12.0, classification="review_worthy"),
        ]
        summary = generate_summary(recs)
        self.assertEqual(summary.total_proposed_duration, 7.0)
        self.assertEqual(summary.total_potentially_removable_duration, 5.0)

    def test_summary_overlapping_intervals_documented(self):
        recs = [
            make_sample_recommendation(rec_id="1", start=0.0, end=5.0, classification="potentially_removable"),
            make_sample_recommendation(rec_id="2", start=3.0, end=8.0, classification="potentially_removable"),
        ]
        summary = generate_summary(recs)
        self.assertEqual(summary.total_proposed_duration, 10.0)
        self.assertEqual(summary.total_potentially_removable_duration, 10.0)


class TestBuildEDLDocument(unittest.TestCase):
    """Tests for building EDL document."""

    def test_build_from_recommendations(self):
        recs = [make_sample_recommendation(rec_id="1"), make_sample_recommendation(rec_id="2", start=5.0, end=8.0)]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        self.assertIsInstance(doc, EDLDocument)
        self.assertEqual(doc.job_id, "test-job")
        self.assertEqual(doc.source_video, "test.mp4")
        self.assertEqual(doc.source_duration, 30.0)
        self.assertEqual(len(doc.recommendations), 2)
        self.assertEqual(doc.schema_version, EDL_SCHEMA_VERSION)
        self.assertEqual(doc.summary.total_recommendations, 2)

    def test_build_preserves_created_at(self):
        created = "2026-01-01T12:00:00Z"
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=[make_sample_recommendation()],
            created_at=created,
        )
        self.assertEqual(doc.created_at, created)

    def test_build_preserves_updated_at(self):
        updated = "2026-01-01T13:00:00Z"
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=[make_sample_recommendation()],
            updated_at=updated,
        )
        self.assertEqual(doc.updated_at, updated)


class TestEDLDocumentSerialization(unittest.TestCase):
    """Tests for EDL document to/from dict conversion."""

    def test_to_dict(self):
        recs = [make_sample_recommendation()]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        data = edl_document_to_dict(doc)
        self.assertEqual(data["schema_version"], EDL_SCHEMA_VERSION)
        self.assertEqual(data["job_id"], "test-job")
        self.assertEqual(len(data["recommendations"]), 1)
        self.assertIn("summary", data)

    def test_from_dict(self):
        data = make_sample_edl_dict()
        doc = edl_document_from_dict(data)
        self.assertIsInstance(doc, EDLDocument)
        self.assertEqual(doc.job_id, "test-job")
        self.assertEqual(len(doc.recommendations), 1)

    def test_from_dict_invalid_raises(self):
        data = make_sample_edl_dict()
        data["schema_version"] = "2.0"
        with self.assertRaises(ValueError):
            edl_document_from_dict(data)

    def test_round_trip(self):
        recs = [make_sample_recommendation(rec_id="1"), make_sample_recommendation(rec_id="2", start=5.0, end=8.0)]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        data = edl_document_to_dict(doc)
        doc2 = edl_document_from_dict(data)
        self.assertEqual(doc.job_id, doc2.job_id)
        self.assertEqual(len(doc.recommendations), len(doc2.recommendations))
        self.assertEqual(doc.recommendations[0].id, doc2.recommendations[0].id)


class TestEDLPersistence(unittest.TestCase):
    """Tests for EDL save/load persistence."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_save_creates_file(self):
        recs = [make_sample_recommendation()]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        path = save_edl(doc, self.temp_dir)
        self.assertTrue(path.exists())
        self.assertEqual(path.name, "edl.json")

    def test_save_load_round_trip(self):
        recs = [
            make_sample_recommendation(rec_id="1", classification="potentially_removable"),
            make_sample_recommendation(rec_id="2", start=5.0, end=8.0, classification="review_worthy"),
        ]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        save_edl(doc, self.temp_dir)
        loaded = load_edl(self.temp_dir)
        self.assertEqual(loaded.job_id, doc.job_id)
        self.assertEqual(len(loaded.recommendations), 2)
        self.assertEqual(loaded.recommendations[0].id, "1")
        self.assertEqual(loaded.recommendations[1].id, "2")

    def test_load_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_edl(self.temp_dir)

    def test_load_malformed_json_raises(self):
        edl_path = get_edl_path(self.temp_dir)
        edl_path.write_text("{ invalid json")
        with self.assertRaises(json.JSONDecodeError):
            load_edl(self.temp_dir)

    def test_load_unsupported_schema_raises(self):
        data = make_sample_edl_dict()
        data["schema_version"] = "2.0"
        edl_path = get_edl_path(self.temp_dir)
        edl_path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            load_edl(self.temp_dir)

    def test_load_invalid_data_raises(self):
        data = make_sample_edl_dict()
        del data["job_id"]
        edl_path = get_edl_path(self.temp_dir)
        edl_path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            load_edl(self.temp_dir)

    def test_atomic_write_preserves_on_failure(self):
        """Test that failed writes don't corrupt existing file."""
        recs = [make_sample_recommendation()]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        save_edl(doc, self.temp_dir)
        edl_path = get_edl_path(self.temp_dir)
        original_content = edl_path.read_text()

        # Make the directory read-only to simulate write failure
        if os.name != "nt":  # chmod doesn't work reliably on Windows
            os.chmod(self.temp_dir, 0o555)
            try:
                with self.assertRaises(OSError):
                    save_edl(doc, self.temp_dir)
            finally:
                os.chmod(self.temp_dir, 0o755)
            # File should be unchanged
            self.assertEqual(edl_path.read_text(), original_content)

    def test_save_creates_parent_directories(self):
        nested_dir = self.temp_dir / "nested" / "job_dir"
        recs = [make_sample_recommendation()]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        path = save_edl(doc, nested_dir)
        self.assertTrue(path.exists())

    def test_windows_compatible_atomic_replace(self):
        if os.name != "nt":
            self.skipTest("Windows-specific test")
        recs = [make_sample_recommendation()]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        path = save_edl(doc, self.temp_dir)
        self.assertTrue(path.exists())


class TestUpdateRecommendationStatus(unittest.TestCase):
    """Tests for updating recommendation review status."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_update_status(self):
        recs = [make_sample_recommendation(rec_id="rec_1"), make_sample_recommendation(rec_id="rec_2", start=5.0, end=8.0)]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        save_edl(doc, self.temp_dir)

        updated = update_edl_recommendation_status(self.temp_dir, "rec_1", "accepted")
        self.assertEqual(updated.recommendations[0].review_status, "accepted")
        self.assertEqual(updated.recommendations[1].review_status, "pending")

    def test_update_status_invalid_raises(self):
        recs = [make_sample_recommendation(rec_id="rec_1")]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        save_edl(doc, self.temp_dir)

        with self.assertRaises(ValueError):
            update_edl_recommendation_status(self.temp_dir, "rec_1", "invalid_status")

    def test_update_nonexistent_raises(self):
        recs = [make_sample_recommendation(rec_id="rec_1")]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        save_edl(doc, self.temp_dir)

        with self.assertRaises(ValueError):
            update_edl_recommendation_status(self.temp_dir, "rec_nonexistent", "accepted")

    def test_update_updates_timestamp(self):
        recs = [make_sample_recommendation(rec_id="rec_1")]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        save_edl(doc, self.temp_dir)
        original_updated = doc.updated_at

        updated = update_edl_recommendation_status(self.temp_dir, "rec_1", "accepted")
        self.assertNotEqual(updated.updated_at, original_updated)

    def test_update_regenerates_summary(self):
        recs = [
            make_sample_recommendation(rec_id="rec_1", classification="potentially_removable"),
            make_sample_recommendation(rec_id="rec_2", classification="review_worthy"),
        ]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        save_edl(doc, self.temp_dir)

        updated = update_edl_recommendation_status(self.temp_dir, "rec_1", "rejected")
        self.assertEqual(updated.summary.by_review_status["rejected"], 1)
        self.assertEqual(updated.summary.by_review_status["pending"], 1)


class TestEDLIntegrationWithPhase31(unittest.TestCase):
    """Integration tests with Phase 3.1 editing_intelligence module."""

    def test_convert_from_analyze_silence_intervals(self):
        from editing_intelligence import analyze_silence_intervals

        transcript = make_valid_transcript(
            segments=[
                {"start": 0.0, "end": 2.0, "text": "First.", "words": []},
                {"start": 8.0, "end": 10.0, "text": "Second.", "words": []},
            ],
            duration=30.0,
        )
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 8.0, "duration": 6.0},
        ])

        recommendations = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5, job_id="test-job")
        self.assertGreater(len(recommendations), 0)

        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recommendations,
        )
        self.assertEqual(doc.job_id, "test-job")
        self.assertEqual(len(doc.recommendations), len(recommendations))

    def test_edl_summary_matches_analysis_summary(self):
        from editing_intelligence import analyze_editing_intelligence

        transcript = make_valid_transcript(
            segments=[
                {"start": 0.0, "end": 2.0, "text": "First.", "words": []},
                {"start": 8.0, "end": 10.0, "text": "Second.", "words": []},
            ],
            duration=30.0,
        )
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 8.0, "duration": 6.0},
        ])

        analysis_result = analyze_editing_intelligence(transcript, silence, job_id="test-job")
        recommendations = analysis_result["recommendations"]

        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recommendations,
        )

        self.assertEqual(doc.summary.total_recommendations, analysis_result["total_recommendations"])


class TestMergeEDLDocuments(unittest.TestCase):
    def _rec(self, rid, status="pending", **overrides):
        base = dict(
            id=rid, type="pause_analysis", classification="natural_pause",
            start=0.0, end=1.0, duration=1.0, confidence=0.5, reason="r",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="u", review_status=status,
        )
        base.update(overrides)
        return EDLRecommendation(**base)

    def _doc(self, recs, created_at="2020-01-01T00:00:00Z"):
        return EDLDocument(
            schema_version=EDL_SCHEMA_VERSION, job_id="job", source_video="v.mp4",
            source_duration=10.0, created_at=created_at, updated_at=created_at,
            recommendations=recs, summary=generate_summary(recs),
        )

    def test_accepted_preserved(self):
        old = self._rec("r1", "accepted", reason="human")
        new = self._rec("r1", "pending", reason="ai")
        merged = merge_edl_documents(self._doc([old]), self._doc([new]))
        self.assertEqual(merged.recommendations[0].reason, "human")
        self.assertEqual(merged.recommendations[0].review_status, "accepted")

    def test_rejected_preserved(self):
        old = self._rec("r1", "rejected")
        new = self._rec("r1", "pending")
        merged = merge_edl_documents(self._doc([old]), self._doc([new]))
        self.assertEqual(merged.recommendations[0].review_status, "rejected")

    def test_modified_preserved_complete(self):
        old = self._rec("r1", "modified", reason="human", confidence=0.9)
        new = self._rec("r1", "pending", reason="ai", confidence=0.1)
        merged = merge_edl_documents(self._doc([old]), self._doc([new]))
        r = merged.recommendations[0]
        self.assertEqual(r.review_status, "modified")
        self.assertEqual(r.reason, "human")
        self.assertEqual(r.confidence, 0.9)

    def test_pending_replaced(self):
        old = self._rec("r1", "pending", reason="old")
        new = self._rec("r1", "pending", reason="fresh")
        merged = merge_edl_documents(self._doc([old]), self._doc([new]))
        self.assertEqual(merged.recommendations[0].reason, "fresh")

    def test_new_ids_added(self):
        new = self._rec("r2", "pending")
        merged = merge_edl_documents(self._doc([]), self._doc([new]))
        self.assertEqual([r.id for r in merged.recommendations], ["r2"])

    def test_removed_reviewed_retained(self):
        old = self._rec("r1", "accepted")
        merged = merge_edl_documents(self._doc([old]), self._doc([]))
        self.assertEqual([r.id for r in merged.recommendations], ["r1"])

    def test_removed_pending_dropped(self):
        old = self._rec("r1", "pending")
        merged = merge_edl_documents(self._doc([old]), self._doc([]))
        self.assertEqual(merged.recommendations, [])

    def test_summary_consistency(self):
        old = self._rec("r1", "accepted")
        new = self._rec("r2", "pending")
        merged = merge_edl_documents(self._doc([old]), self._doc([new]))
        self.assertEqual(merged.summary, generate_summary(merged.recommendations))

    def test_created_at_preserved(self):
        old = self._rec("r1", "accepted")
        new = self._rec("r1", "pending")
        merged = merge_edl_documents(self._doc([old], created_at="2020-01-01T00:00:00Z"),
                                    self._doc([new], created_at="2021-01-01T00:00:00Z"))
        self.assertEqual(merged.created_at, "2020-01-01T00:00:00Z")

    def test_updated_at_refreshed(self):
        old = self._rec("r1", "accepted")
        new = self._rec("r1", "pending")
        merged = merge_edl_documents(self._doc([old]), self._doc([new]))
        self.assertNotEqual(merged.updated_at, "2020-01-01T00:00:00Z")


class TestUpdateRecommendationSafety(unittest.TestCase):
    """Safety tests for update_edl_recommendation (Phase 3.4.3.3.5)."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _save_sample_edl(self):
        recs = [
            make_sample_recommendation(rec_id="rec_1", start=2.0, end=5.0, classification="potentially_removable"),
            make_sample_recommendation(rec_id="rec_2", start=5.0, end=8.0, classification="review_worthy"),
        ]
        doc = build_edl_document(
            job_id="test-job",
            source_video="test.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        save_edl(doc, self.temp_dir)
        return doc

    def _get_rec(self, doc, rec_id):
        for r in doc.recommendations:
            if r.id == rec_id:
                return r
        return None

    def test_immutable_fields_remain_unchanged(self):
        self._save_sample_edl()
        updated = update_edl_recommendation(self.temp_dir, "rec_1", {
            "classification": "natural_pause",
            "reason": "updated reason",
        })
        r = self._get_rec(updated, "rec_1")
        self.assertEqual(r.id, "rec_1")
        self.assertEqual(r.type, "pause_analysis")
        self.assertEqual(r.classification, "natural_pause")
        self.assertEqual(r.reason, "updated reason")
        reloaded = load_edl(self.temp_dir)
        self.assertEqual(self._get_rec(reloaded, "rec_1").classification, "natural_pause")

    def test_summary_recomputed_after_modification(self):
        self._save_sample_edl()
        updated = update_edl_recommendation(self.temp_dir, "rec_1", {"end": 6.0})
        r = self._get_rec(updated, "rec_1")
        self.assertEqual(r.end, 6.0)
        self.assertEqual(r.duration, 4.0)
        self.assertEqual(r.review_status, "modified")
        self.assertEqual(updated.summary.total_proposed_duration, 7.0)
        self.assertEqual(updated.summary.by_review_status["modified"], 1)

    def test_updated_at_refreshed(self):
        self._save_sample_edl()
        original_updated = load_edl(self.temp_dir).updated_at
        updated = update_edl_recommendation(self.temp_dir, "rec_1", {"classification": "natural_pause"})
        self.assertNotEqual(updated.updated_at, original_updated)

    def test_persistence_failure_raises(self):
        self._save_sample_edl()
        with patch("edl.save_edl", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                update_edl_recommendation(self.temp_dir, "rec_1", {"classification": "natural_pause"})

    def test_no_persisted_changes_after_failed_validation(self):
        self._save_sample_edl()
        with self.assertRaises(ValueError):
            update_edl_recommendation(self.temp_dir, "rec_1", {"end": 1.0})
        loaded = load_edl(self.temp_dir)
        r = self._get_rec(loaded, "rec_1")
        self.assertEqual(r.end, 5.0)
        self.assertEqual(r.duration, 3.0)
        self.assertEqual(r.classification, "potentially_removable")
        self.assertEqual(r.review_status, "pending")

    def test_no_persisted_changes_after_failed_save(self):
        self._save_sample_edl()
        original = load_edl(self.temp_dir)
        with patch("edl.save_edl", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                update_edl_recommendation(self.temp_dir, "rec_1", {"classification": "natural_pause"})
        loaded = load_edl(self.temp_dir)
        r = self._get_rec(loaded, "rec_1")
        self.assertEqual(r.classification, "potentially_removable")
        self.assertEqual(r.reason, self._get_rec(original, "rec_1").reason)
        self.assertEqual(loaded.updated_at, original.updated_at)


class TestBuildEditPlan(unittest.TestCase):
    """Tests for the Phase 3.5 read-only EDL Edit-Plan Compiler."""

    def _doc(self, recs, source_duration=100.0):
        return build_edl_document(
            job_id="job1",
            source_video="input.mp4",
            source_duration=source_duration,
            recommendations=recs,
        )

    def _rec(self, rid, classification, start, end, status):
        return make_sample_recommendation(
            rec_id=rid,
            classification=classification,
            start=start,
            end=end,
            review_status=status,
        )

    def test_accepted_potentially_removable_is_removed(self):
        plan = build_edit_plan(self._doc([
            self._rec("r1", "potentially_removable", 10.0, 20.0, "accepted"),
        ]))
        self.assertEqual(plan.removal_count, 1)
        self.assertEqual((plan.removals[0].start, plan.removals[0].end), (10.0, 20.0))
        self.assertEqual(plan.removed_duration, 10.0)

    def test_modified_potentially_removable_is_removed(self):
        plan = build_edit_plan(self._doc([
            self._rec("r1", "potentially_removable", 5.0, 8.0, "modified"),
        ]))
        self.assertEqual(plan.removal_count, 1)
        self.assertEqual(plan.removed_duration, 3.0)

    def test_accepted_long_silence_is_removed(self):
        plan = build_edit_plan(self._doc([
            self._rec("r1", "long_silence", 30.0, 45.0, "accepted"),
        ]))
        self.assertEqual(plan.removal_count, 1)
        self.assertEqual(plan.removed_duration, 15.0)

    def test_pending_excluded(self):
        plan = build_edit_plan(self._doc([
            self._rec("r1", "potentially_removable", 10.0, 20.0, "pending"),
        ]))
        self.assertEqual(plan.removal_count, 0)
        self.assertEqual(plan.keeps[0].start, 0.0)
        self.assertEqual(plan.keeps[0].end, 100.0)

    def test_rejected_excluded(self):
        plan = build_edit_plan(self._doc([
            self._rec("r1", "potentially_removable", 10.0, 20.0, "rejected"),
        ]))
        self.assertEqual(plan.removal_count, 0)

    def test_non_removable_classifications_excluded(self):
        recs = [
            self._rec("r1", "natural_pause", 10.0, 20.0, "accepted"),
            self._rec("r2", "review_worthy", 30.0, 40.0, "modified"),
            self._rec("r3", "uncertain", 50.0, 60.0, "accepted"),
        ]
        plan = build_edit_plan(self._doc(recs))
        self.assertEqual(plan.removal_count, 0)
        self.assertEqual(len(plan.keeps), 1)
        self.assertEqual((plan.keeps[0].start, plan.keeps[0].end), (0.0, 100.0))

    def test_overlapping_intervals_merged(self):
        recs = [
            self._rec("r1", "potentially_removable", 10.0, 25.0, "accepted"),
            self._rec("r2", "potentially_removable", 20.0, 30.0, "accepted"),
        ]
        plan = build_edit_plan(self._doc(recs))
        self.assertEqual(plan.removal_count, 1)
        self.assertEqual((plan.removals[0].start, plan.removals[0].end), (10.0, 30.0))
        self.assertEqual(plan.removed_duration, 20.0)

    def test_adjacent_intervals_merged(self):
        recs = [
            self._rec("r1", "potentially_removable", 10.0, 20.0, "accepted"),
            self._rec("r2", "potentially_removable", 20.0, 30.0, "accepted"),
        ]
        plan = build_edit_plan(self._doc(recs))
        self.assertEqual(plan.removal_count, 1)
        self.assertEqual((plan.removals[0].start, plan.removals[0].end), (10.0, 30.0))

    def test_out_of_bounds_clamped(self):
        recs = [
            self._rec("r1", "potentially_removable", -5.0, 150.0, "accepted"),
        ]
        plan = build_edit_plan(self._doc(recs, source_duration=100.0))
        self.assertEqual(plan.removal_count, 1)
        self.assertEqual((plan.removals[0].start, plan.removals[0].end), (0.0, 100.0))
        self.assertEqual(plan.keeps, [])

    def test_invalid_intervals_dropped(self):
        recs = [
            self._rec("r1", "potentially_removable", 50.0, 40.0, "accepted"),
            self._rec("r2", "potentially_removable", 20.0, 20.0, "accepted"),
        ]
        plan = build_edit_plan(self._doc(recs))
        self.assertEqual(plan.removal_count, 0)

    def test_non_finite_intervals_dropped(self):
        recs = [
            self._rec("r1", "potentially_removable", float("nan"), 20.0, "accepted"),
        ]
        plan = build_edit_plan(self._doc(recs))
        self.assertEqual(plan.removal_count, 0)

    def test_segments_sorted_chronologically(self):
        recs = [
            self._rec("r1", "potentially_removable", 60.0, 70.0, "accepted"),
            self._rec("r2", "potentially_removable", 10.0, 20.0, "accepted"),
            self._rec("r3", "potentially_removable", 35.0, 45.0, "accepted"),
        ]
        plan = build_edit_plan(self._doc(recs))
        starts = [s.start for s in plan.removals]
        self.assertEqual(starts, [10.0, 35.0, 60.0])

    def test_keep_segments_complement(self):
        recs = [
            self._rec("r1", "potentially_removable", 10.0, 20.0, "accepted"),
            self._rec("r2", "potentially_removable", 30.0, 40.0, "accepted"),
        ]
        plan = build_edit_plan(self._doc(recs, source_duration=100.0))
        keeps = [(s.start, s.end) for s in plan.keeps]
        self.assertEqual(keeps, [(0.0, 10.0), (20.0, 30.0), (40.0, 100.0)])

    def test_totals_and_counts_consistent(self):
        recs = [
            self._rec("r1", "potentially_removable", 10.0, 20.0, "accepted"),
            self._rec("r2", "long_silence", 30.0, 55.0, "modified"),
        ]
        plan = build_edit_plan(self._doc(recs, source_duration=100.0))
        self.assertEqual(plan.removal_count, 2)
        self.assertEqual(plan.removed_duration, 35.0)
        self.assertEqual(plan.kept_duration, 65.0)
        self.assertAlmostEqual(
            plan.removed_duration + plan.kept_duration, 100.0, places=6
        )
        self.assertAlmostEqual(
            sum(s.duration for s in plan.removals), plan.removed_duration, places=6
        )

    def test_empty_removal_plan_keeps_whole_source(self):
        plan = build_edit_plan(self._doc([], source_duration=100.0))
        self.assertEqual(plan.removal_count, 0)
        self.assertEqual(len(plan.keeps), 1)
        self.assertEqual((plan.keeps[0].start, plan.keeps[0].end), (0.0, 100.0))
        self.assertEqual(plan.kept_duration, 100.0)

    def test_zero_duration_source_handled_safely(self):
        plan = build_edit_plan(self._doc(
            [self._rec("r1", "potentially_removable", 0.0, 10.0, "accepted")],
            source_duration=0.0,
        ))
        self.assertEqual(plan.removal_count, 0)
        self.assertEqual(plan.keeps, [])
        self.assertEqual(plan.removed_duration, 0.0)
        self.assertEqual(plan.kept_duration, 0.0)

    def test_review_complete_without_pending(self):
        recs = [self._rec("r1", "potentially_removable", 10.0, 20.0, "accepted")]
        plan = build_edit_plan(self._doc(recs))
        self.assertTrue(plan.review_complete)

    def test_review_incomplete_with_pending(self):
        recs = [
            self._rec("r1", "potentially_removable", 10.0, 20.0, "accepted"),
            self._rec("r2", "natural_pause", 50.0, 60.0, "pending"),
        ]
        plan = build_edit_plan(self._doc(recs))
        self.assertFalse(plan.review_complete)
        # Pending unrelated recommendation does not block eligible removal.
        self.assertEqual(plan.removal_count, 1)

    def test_input_edl_immutability(self):
        recs = [
            self._rec("r1", "potentially_removable", 10.0, 20.0, "accepted"),
            self._rec("r2", "long_silence", 20.0, 30.0, "modified"),
        ]
        doc = self._doc(recs)
        before = edl_document_to_dict(doc)
        build_edit_plan(doc)
        after = edl_document_to_dict(doc)
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()