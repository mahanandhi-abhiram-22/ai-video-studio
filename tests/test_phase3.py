"""Tests for Phase 3 Milestone 3.1 - Editing Intelligence Engine.

Tests the core analysis logic for pause classification and
edit recommendation generation.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from editing_intelligence import (
    Recommendation,
    VALID_CLASSIFICATIONS,
    VALID_REVIEW_STATUSES,
    validate_transcript,
    validate_silence,
    get_transcript_context,
    has_word_timestamp_overlap,
    get_sentence_boundary_info,
    compute_recommendation_id,
    classify_pause,
    analyze_silence_intervals,
    analyze_editing_intelligence,
)


def make_valid_transcript(
    segments: list[dict] | None = None,
    success: bool = True,
    duration: float = 30.0,
    error: str | None = None,
) -> dict:
    """Create a valid transcript dict for testing."""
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
    """Create a valid silence dict for testing."""
    if intervals is None:
        intervals = [
            {"start": 2.0, "end": 4.0, "duration": 2.0},
        ]
    # Ensure all intervals have duration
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


class TestValidation(unittest.TestCase):
    """Tests for input validation."""

    def test_validate_transcript_valid(self):
        """Valid transcript passes validation."""
        transcript = make_valid_transcript()
        valid, error = validate_transcript(transcript)
        self.assertTrue(valid)
        self.assertIsNone(error)

    def test_validate_transcript_none(self):
        """None transcript fails validation."""
        valid, error = validate_transcript(None)
        self.assertFalse(valid)
        self.assertIn("None", error)

    def test_validate_transcript_not_dict(self):
        """Non-dict transcript fails validation."""
        valid, error = validate_transcript("not a dict")
        self.assertFalse(valid)
        self.assertIn("dictionary", error)

    def test_validate_transcript_failed(self):
        """Failed transcription fails validation."""
        transcript = make_valid_transcript(success=False, error="Model load failed")
        valid, error = validate_transcript(transcript)
        self.assertFalse(valid)
        self.assertIn("failed", error.lower())

    def test_validate_transcript_missing_segments(self):
        """Missing segments field fails validation."""
        transcript = make_valid_transcript()
        del transcript["segments"]
        valid, error = validate_transcript(transcript)
        self.assertFalse(valid)
        self.assertIn("segments", error)

    def test_validate_transcript_segments_not_list(self):
        """Non-list segments fails validation."""
        transcript = make_valid_transcript(segments="not a list")
        valid, error = validate_transcript(transcript)
        self.assertFalse(valid)
        self.assertIn("list", error)

    def test_validate_transcript_segment_missing_timestamps(self):
        """Segment missing start/end - validation passes, analysis handles."""
        transcript = make_valid_transcript(segments=[{"text": "Hello"}])
        valid, error = validate_transcript(transcript)
        self.assertTrue(valid)  # Validation now only checks structure

    def test_validate_transcript_negative_timestamp(self):
        """Negative timestamp - validation passes, analysis handles."""
        transcript = make_valid_transcript(segments=[{"start": -1.0, "end": 2.0, "text": "Hi"}])
        valid, error = validate_transcript(transcript)
        self.assertTrue(valid)

    def test_validate_transcript_reversed_timestamps(self):
        """End before start - validation passes, analysis handles."""
        transcript = make_valid_transcript(segments=[{"start": 5.0, "end": 2.0, "text": "Hi"}])
        valid, error = validate_transcript(transcript)
        self.assertTrue(valid)

    def test_validate_transcript_invalid_timestamp_type(self):
        """Non-numeric timestamp - validation passes, analysis handles."""
        transcript = make_valid_transcript(segments=[{"start": "abc", "end": 2.0, "text": "Hi"}])
        valid, error = validate_transcript(transcript)
        self.assertTrue(valid)

    def test_validate_silence_valid(self):
        """Valid silence passes validation."""
        silence = make_valid_silence()
        valid, error = validate_silence(silence)
        self.assertTrue(valid)
        self.assertIsNone(error)

    def test_validate_silence_none(self):
        """None silence fails validation."""
        valid, error = validate_silence(None)
        self.assertFalse(valid)
        self.assertIn("None", error)

    def test_validate_silence_failed(self):
        """Failed silence detection fails validation."""
        silence = make_valid_silence(success=False, error="FFmpeg error")
        valid, error = validate_silence(silence)
        self.assertFalse(valid)
        self.assertIn("failed", error.lower())

    def test_validate_silence_missing_intervals(self):
        """Missing intervals field fails validation."""
        silence = make_valid_silence()
        del silence["silence_intervals"]
        valid, error = validate_silence(silence)
        self.assertFalse(valid)
        self.assertIn("silence_intervals", error)

    def test_validate_silence_interval_missing_fields(self):
        """Interval missing required fields - validation passes, analysis skips."""
        silence = make_valid_silence(intervals=[{"start": 1.0}])
        valid, error = validate_silence(silence)
        self.assertTrue(valid)  # Validation now only checks structure
        # Analysis should skip invalid intervals
        transcript = make_valid_transcript()
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        self.assertEqual(len(recs), 0)  # No valid intervals

    def test_validate_silence_negative_values(self):
        """Negative interval values - validation passes, analysis skips."""
        silence = make_valid_silence(intervals=[{"start": -1.0, "end": 2.0, "duration": 2.0}])
        valid, error = validate_silence(silence)
        self.assertTrue(valid)
        transcript = make_valid_transcript()
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        self.assertEqual(len(recs), 0)

    def test_validate_silence_reversed_interval(self):
        """End before start - validation passes, analysis skips."""
        silence = make_valid_silence(intervals=[{"start": 5.0, "end": 2.0, "duration": 2.0}])
        valid, error = validate_silence(silence)
        self.assertTrue(valid)
        transcript = make_valid_transcript()
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        self.assertEqual(len(recs), 0)


class TestTranscriptContext(unittest.TestCase):
    """Tests for transcript context extraction."""

    def test_get_context_before(self):
        """Get context before a time."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "First sentence."},
            {"start": 3.0, "end": 5.0, "text": "Second sentence."},
            {"start": 6.0, "end": 8.0, "text": "Third sentence."},
        ]
        # Time is between First and Second
        context = get_transcript_context(segments, 2.5, before=True)
        self.assertIn("First", context)

    def test_get_context_after(self):
        """Get context after a time."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "First sentence."},
            {"start": 3.0, "end": 5.0, "text": "Second sentence."},
            {"start": 6.0, "end": 8.0, "text": "Third sentence."},
        ]
        # Time is between First and Second
        context = get_transcript_context(segments, 2.5, before=False)
        self.assertIn("Second", context)
        self.assertIn("Third", context)

    def test_get_context_empty_segments(self):
        """Empty segments returns empty string."""
        context = get_transcript_context([], 5.0)
        self.assertEqual(context, "")

    def test_get_context_max_chars(self):
        """Context respects max_chars limit."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "A" * 50},
            {"start": 3.0, "end": 5.0, "text": "B" * 50},
        ]
        context = get_transcript_context(segments, 4.0, before=True, max_chars=30)
        self.assertLessEqual(len(context), 30)


class TestWordTimestampOverlap(unittest.TestCase):
    """Tests for word timestamp overlap detection."""

    def test_has_overlap_true(self):
        """Detects overlap when word falls in silence interval."""
        segments = [
            {"start": 0.0, "end": 5.0, "text": "Hello world", "words": [
                {"word": "Hello", "start": 0.5, "end": 1.0},
                {"word": "world", "start": 2.0, "end": 2.5},
            ]},
        ]
        # Silence from 1.5 to 3.0 overlaps with "world" (2.0-2.5)
        self.assertTrue(has_word_timestamp_overlap(segments, 1.5, 3.0))

    def test_has_overlap_false(self):
        """No overlap when words outside silence interval."""
        segments = [
            {"start": 0.0, "end": 5.0, "text": "Hello world", "words": [
                {"word": "Hello", "start": 0.5, "end": 1.0},
                {"word": "world", "start": 2.0, "end": 2.5},
            ]},
        ]
        # Silence from 3.0 to 4.0 - no overlap
        self.assertFalse(has_word_timestamp_overlap(segments, 3.0, 4.0))

    def test_has_overlap_no_words(self):
        """No words means no overlap."""
        segments = [
            {"start": 0.0, "end": 5.0, "text": "Hello world", "words": []},
        ]
        self.assertFalse(has_word_timestamp_overlap(segments, 1.0, 3.0))

    def test_has_overlap_empty_segments(self):
        """Empty segments means no overlap."""
        self.assertFalse(has_word_timestamp_overlap([], 1.0, 3.0))


class TestSentenceBoundary(unittest.TestCase):
    """Tests for sentence boundary detection."""

    def test_boundary_at_segment_end(self):
        """Detects sentence boundary at segment end with punctuation."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "Hello world."},
            {"start": 3.0, "end": 5.0, "text": "How are you?"},
        ]
        before, after = get_sentence_boundary_info(segments, 2.0)
        self.assertTrue(before)
        self.assertFalse(after)

    def test_boundary_at_segment_start(self):
        """Detects sentence boundary at segment start with capital."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "Hello world."},
            {"start": 3.0, "end": 5.0, "text": "How are you?"},
        ]
        before, after = get_sentence_boundary_info(segments, 3.0)
        self.assertFalse(before)
        self.assertTrue(after)

    def test_no_boundary_without_punctuation(self):
        """No boundary when no punctuation."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "Hello world"},
            {"start": 3.0, "end": 5.0, "text": "how are you"},
        ]
        before, after = get_sentence_boundary_info(segments, 2.0)
        self.assertFalse(before)
        before2, after2 = get_sentence_boundary_info(segments, 3.0)
        self.assertFalse(after2)

    def test_tolerance(self):
        """Respects tolerance window."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "Hello world."},
        ]
        # Within tolerance (0.5 default)
        before, _ = get_sentence_boundary_info(segments, 2.3, tolerance=0.5)
        self.assertTrue(before)
        # Outside tolerance
        before2, _ = get_sentence_boundary_info(segments, 3.0, tolerance=0.5)
        self.assertFalse(before2)


class TestRecommendationID(unittest.TestCase):
    """Tests for deterministic recommendation ID generation."""

    def test_deterministic_id(self):
        """Same input produces same ID."""
        id1 = compute_recommendation_id("job1", 1.0, 3.0, "potentially_removable")
        id2 = compute_recommendation_id("job1", 1.0, 3.0, "potentially_removable")
        self.assertEqual(id1, id2)

    def test_different_inputs_different_ids(self):
        """Different inputs produce different IDs."""
        id1 = compute_recommendation_id("job1", 1.0, 3.0, "potentially_removable")
        id2 = compute_recommendation_id("job1", 1.0, 4.0, "potentially_removable")
        id3 = compute_recommendation_id("job2", 1.0, 3.0, "potentially_removable")
        id4 = compute_recommendation_id("job1", 1.0, 3.0, "review_worthy")
        self.assertNotEqual(id1, id2)
        self.assertNotEqual(id1, id3)
        self.assertNotEqual(id1, id4)

    def test_id_format(self):
        """ID has expected format."""
        id1 = compute_recommendation_id("job1", 1.0, 3.0, "test")
        self.assertTrue(id1.startswith("rec_"))
        self.assertEqual(len(id1), 16)  # "rec_" + 12 chars


class TestClassifyPause(unittest.TestCase):
    """Tests for pause classification logic."""

    def test_short_pause_natural(self):
        """Short pause classified as natural_pause."""
        classif, conf, reason, risk, uncert = classify_pause(
            2.0, 3.0, 1.0, [],  # 1.0s duration, below default 1.5s threshold
            min_pause_duration=1.5,
        )
        self.assertEqual(classif, "natural_pause")
        self.assertGreaterEqual(conf, 0.8)

    def test_medium_pause_no_transcript_uncertain(self):
        """Medium pause with no transcript is uncertain."""
        classif, conf, reason, risk, uncert = classify_pause(
            2.0, 5.0, 3.0, [],  # 3.0s duration
            min_pause_duration=1.5,
            long_pause_threshold=5.0,
        )
        self.assertEqual(classif, "uncertain")
        self.assertLess(conf, 0.5)

    def test_long_pause_no_transcript_long_silence(self):
        """Long pause with no transcript is long_silence."""
        classif, conf, reason, risk, uncert = classify_pause(
            2.0, 8.0, 6.0, [],  # 6.0s duration
            min_pause_duration=1.5,
            long_pause_threshold=5.0,
        )
        self.assertEqual(classif, "long_silence")
        self.assertLess(conf, 0.5)

    def test_word_overlap_uncertain(self):
        """Word timestamp overlap makes classification uncertain."""
        segments = [{
            "start": 0.0, "end": 5.0, "text": "Hello world", "words": [
                {"word": "world", "start": 2.0, "end": 2.5},
            ]
        }]
        classif, conf, reason, risk, uncert = classify_pause(
            1.5, 3.0, 1.5, segments,
            min_pause_duration=1.5,
        )
        self.assertEqual(classif, "uncertain")
        self.assertLess(conf, 0.3)

    def test_sentence_boundary_long_pause_potentially_removable(self):
        """Long pause at sentence boundary is potentially_removable."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "First sentence."},
            {"start": 7.0, "end": 9.0, "text": "Second sentence."},
        ]
        classif, conf, reason, risk, uncert = classify_pause(
            2.0, 7.0, 5.0, segments,
            min_pause_duration=1.5,
            long_pause_threshold=5.0,
        )
        self.assertEqual(classif, "potentially_removable")
        self.assertGreaterEqual(conf, 0.6)

    def test_sentence_boundary_medium_pause_review_worthy(self):
        """Medium pause at sentence boundary is review_worthy."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "First sentence."},
            {"start": 5.0, "end": 7.0, "text": "Second sentence."},
        ]
        classif, conf, reason, risk, uncert = classify_pause(
            2.0, 5.0, 3.0, segments,
            min_pause_duration=1.5,
            long_pause_threshold=5.0,
        )
        self.assertEqual(classif, "review_worthy")

    def test_speech_gap_long_potentially_removable(self):
        """Long speech gap is potentially_removable."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "First"},
            {"start": 8.0, "end": 10.0, "text": "Second"},
        ]
        classif, conf, reason, risk, uncert = classify_pause(
            2.0, 8.0, 6.0, segments,
            min_pause_duration=1.5,
            long_pause_threshold=5.0,
        )
        self.assertEqual(classif, "potentially_removable")

    def test_speech_gap_medium_review_worthy(self):
        """Medium speech gap is review_worthy."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "First"},
            {"start": 5.0, "end": 7.0, "text": "Second"},
        ]
        classif, conf, reason, risk, uncert = classify_pause(
            2.0, 5.0, 3.0, segments,
            min_pause_duration=1.5,
            long_pause_threshold=5.0,
        )
        self.assertEqual(classif, "review_worthy")

    def test_unaligned_long_silence(self):
        """Long silence not at boundary is long_silence."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "Middle of sentence"},
            {"start": 10.0, "end": 12.0, "text": "More text"},
        ]
        # Pause in middle, not at boundary
        classif, conf, reason, risk, uncert = classify_pause(
            4.0, 10.0, 6.0, segments,
            min_pause_duration=1.5,
            long_pause_threshold=5.0,
        )
        self.assertEqual(classif, "long_silence")

    def test_unaligned_medium_review_worthy(self):
        """Medium unaligned pause is review_worthy."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "Middle of sentence"},
            {"start": 5.0, "end": 7.0, "text": "More text"},
        ]
        classif, conf, reason, risk, uncert = classify_pause(
            3.0, 5.0, 2.0, segments,
            min_pause_duration=1.5,
            long_pause_threshold=5.0,
        )
        self.assertEqual(classif, "review_worthy")


class TestAnalyzeSilenceIntervals(unittest.TestCase):
    """Tests for the main analysis function."""

    def test_short_pauses_filtered(self):
        """Pauses below threshold are filtered out."""
        transcript = make_valid_transcript()
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 2.5, "duration": 0.5},  # Below 1.5s
        ])
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        self.assertEqual(len(recs), 0)

    def test_medium_pause_produces_recommendation(self):
        """Medium pause produces recommendation."""
        transcript = make_valid_transcript()
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 4.0, "duration": 2.0},
        ])
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].duration, 2.0)

    def test_multiple_intervals(self):
        """Multiple silence intervals produce multiple recommendations."""
        transcript = make_valid_transcript()
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 4.0, "duration": 2.0},
            {"start": 5.0, "end": 8.0, "duration": 3.0},
        ])
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        self.assertEqual(len(recs), 2)

    def test_sorted_by_start_time(self):
        """Recommendations sorted by start time."""
        transcript = make_valid_transcript()
        silence = make_valid_silence(intervals=[
            {"start": 10.0, "end": 12.0, "duration": 2.0},
            {"start": 2.0, "end": 4.0, "duration": 2.0},
        ])
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        self.assertEqual(recs[0].start, 2.0)
        self.assertEqual(recs[1].start, 10.0)

    def test_overlapping_intervals_deduplicated(self):
        """Overlapping recommendations are deduplicated (keep higher confidence)."""
        transcript = make_valid_transcript(
            segments=[
                {"start": 0.0, "end": 2.0, "text": "First.", "words": []},
                {"start": 5.0, "end": 7.0, "text": "Second.", "words": []},
            ]
        )
        # Two overlapping intervals covering same gap
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 5.5, "duration": 3.5},
            {"start": 2.5, "end": 5.0, "duration": 2.5},
        ])
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        # Should keep only one (the one with higher confidence)
        self.assertEqual(len(recs), 1)

    def test_invalid_interval_skipped(self):
        """Invalid intervals are skipped with warning."""
        transcript = make_valid_transcript()
        silence = make_valid_silence(intervals=[
            {"start": 5.0, "end": 2.0, "duration": -3.0},  # Invalid
            {"start": 3.0, "end": 5.0, "duration": 2.0},   # Valid
        ])
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].start, 3.0)

    def test_no_transcript_conservative(self):
        """Without transcript, classifications are conservative."""
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 8.0, "duration": 6.0},
        ])
        recs = analyze_silence_intervals(None, silence, min_pause_duration=1.5)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "long_silence")
        self.assertLess(recs[0].confidence, 0.5)

    def test_failed_transcript_treated_as_missing(self):
        """Failed transcript treated as missing."""
        transcript = make_valid_transcript(success=False, error="Model failed")
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 5.0, "duration": 3.0},
        ])
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "uncertain")

    def test_empty_transcript_conservative(self):
        """Empty transcript (no segments) treated conservatively."""
        transcript = make_valid_transcript(segments=[])
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 5.0, "duration": 3.0},
        ])
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "uncertain")

    def test_speech_gap_analysis(self):
        """Speech gaps not in silence intervals are analyzed."""
        transcript = make_valid_transcript(
            segments=[
                {"start": 0.0, "end": 2.0, "text": "First.", "words": []},
                {"start": 6.0, "end": 8.0, "text": "Second.", "words": []},
            ],
            duration=10.0,
        )
        silence = make_valid_silence(intervals=[])  # No silence detected
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        # Should find the 4s gap between segments
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].type, "speech_gap_analysis")
        self.assertAlmostEqual(recs[0].duration, 4.0, places=1)

    def test_speech_gap_covered_by_silence_not_duplicated(self):
        """Speech gaps already covered by silence are not duplicated."""
        transcript = make_valid_transcript(
            segments=[
                {"start": 0.0, "end": 2.0, "text": "First.", "words": []},
                {"start": 6.0, "end": 8.0, "text": "Second.", "words": []},
            ],
        )
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 6.0, "duration": 4.0},  # Covers the gap
        ])
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        # Should only have one recommendation (from silence)
        self.assertEqual(len(recs), 1)

    def test_deterministic_ids_across_runs(self):
        """Same input produces same recommendation IDs."""
        transcript = make_valid_transcript()
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 5.0, "duration": 3.0},
        ])
        recs1 = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5, job_id="job1")
        recs2 = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5, job_id="job1")
        self.assertEqual(recs1[0].id, recs2[0].id)

    def test_confidence_range(self):
        """Confidence is always 0.0-1.0."""
        transcript = make_valid_transcript()
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 5.0, "duration": 3.0},
        ])
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5)
        for rec in recs:
            self.assertGreaterEqual(rec.confidence, 0.0)
            self.assertLessEqual(rec.confidence, 1.0)

    def test_no_recommendation_overlaps_spoken_words(self):
        """Recommendations don't overlap with word timestamps."""
        transcript = make_valid_transcript(
            segments=[{
                "start": 0.0, "end": 10.0, "text": "Hello world test", "words": [
                    {"word": "Hello", "start": 0.5, "end": 1.0},
                    {"word": "world", "start": 2.0, "end": 2.5},
                    {"word": "test", "start": 4.0, "end": 4.5},
                ]},
            ]
        )
        # Silence overlapping with words
        silence = make_valid_silence(intervals=[
            {"start": 1.5, "end": 3.0, "duration": 1.5},  # Overlaps "world"
        ])
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.0)
        # Should be classified as uncertain due to word overlap
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "uncertain")

    def test_all_fields_present(self):
        """Recommendations have all required fields."""
        transcript = make_valid_transcript()
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 5.0, "duration": 3.0},
        ])
        recs = analyze_silence_intervals(transcript, silence, min_pause_duration=1.5, job_id="job1")
        rec = recs[0]
        # Check all fields
        self.assertIsNotNone(rec.id)
        self.assertEqual(rec.type, "pause_analysis")
        self.assertIn(rec.classification, VALID_CLASSIFICATIONS)
        self.assertIsInstance(rec.start, float)
        self.assertIsInstance(rec.end, float)
        self.assertIsInstance(rec.duration, float)
        self.assertIsInstance(rec.confidence, float)
        self.assertIsInstance(rec.reason, str)
        self.assertIsInstance(rec.transcript_context_before, str)
        self.assertIsInstance(rec.transcript_context_after, str)
        self.assertIsInstance(rec.risk, str)
        self.assertIsInstance(rec.uncertainty, str)
        self.assertIn(rec.review_status, VALID_REVIEW_STATUSES)


class TestAnalyzeEditingIntelligence(unittest.TestCase):
    """Tests for the main entry point function."""

    def test_basic_analysis(self):
        """Basic analysis works end-to-end."""
        transcript = make_valid_transcript()
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 5.0, "duration": 3.0},
        ])
        result = analyze_editing_intelligence(transcript, silence, job_id="job1")
        self.assertIn("recommendations", result)
        self.assertEqual(result["total_recommendations"], 1)
        self.assertTrue(result["has_transcript"])
        self.assertTrue(result["has_silence"])

    def test_settings_override(self):
        """Settings override default thresholds."""
        transcript = make_valid_transcript()
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 3.5, "duration": 1.5},  # 1.5s
        ])
        # Default min_pause is 1.5, so this would be included
        # With higher threshold, it should be excluded
        settings = {"editing_intelligence": {"min_pause_duration": 2.0}}
        result = analyze_editing_intelligence(transcript, silence, settings=settings, job_id="job1")
        self.assertEqual(result["total_recommendations"], 0)

    def test_settings_fallback_to_edit_suggestions(self):
        """Falls back to edit_suggestions settings."""
        transcript = make_valid_transcript()
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 3.5, "duration": 1.5},
        ])
        settings = {"edit_suggestions": {"min_pause_duration": 2.0}}
        result = analyze_editing_intelligence(transcript, silence, settings=settings, job_id="job1")
        self.assertEqual(result["total_recommendations"], 0)

    def test_missing_transcript_flag(self):
        """Missing transcript flagged in result."""
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 5.0, "duration": 3.0},
        ])
        result = analyze_editing_intelligence(None, silence, job_id="job1")
        self.assertFalse(result["has_transcript"])
        self.assertTrue(result["has_silence"])

    def test_missing_silence_flag(self):
        """Missing silence flagged in result."""
        transcript = make_valid_transcript()
        result = analyze_editing_intelligence(transcript, None, job_id="job1")
        self.assertTrue(result["has_transcript"])
        self.assertFalse(result["has_silence"])

    def test_summary_counts(self):
        """Summary counts by classification."""
        transcript = make_valid_transcript(
            segments=[
                {"start": 0.0, "end": 2.0, "text": "First.", "words": []},
                {"start": 8.0, "end": 10.0, "text": "Second.", "words": []},
            ]
        )
        silence = make_valid_silence(intervals=[
            {"start": 2.0, "end": 8.0, "duration": 6.0},  # long_silence / potentially_removable
        ])
        result = analyze_editing_intelligence(transcript, silence, job_id="job1")
        self.assertIn("by_classification", result)
        self.assertIn("total_recommended_cut_duration", result)


class TestRecommendationDataclass(unittest.TestCase):
    """Tests for Recommendation dataclass."""

    def test_asdict_conversion(self):
        """Recommendation converts to dict correctly."""
        rec = Recommendation(
            id="rec_test",
            type="pause_analysis",
            classification="potentially_removable",
            start=1.0,
            end=3.0,
            duration=2.0,
            confidence=0.75,
            reason="Test reason",
            transcript_context_before="Before",
            transcript_context_after="After",
            risk="Low",
            uncertainty="None",
            review_status="pending",
        )
        d = rec.__dict__
        self.assertEqual(d["id"], "rec_test")
        self.assertEqual(d["classification"], "potentially_removable")
        self.assertEqual(d["confidence"], 0.75)


if __name__ == "__main__":
    unittest.main()