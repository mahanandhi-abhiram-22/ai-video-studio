"""Tests for Phase 5.1 - AI Editing Intelligence: Filler-Word Detection.

All tests use synthetic transcript data (no real media, no pipeline run, no
database or EDL files touched). They verify detection, timestamp handling,
context-sensitive safety, determinism, and EDL integration.
"""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from filler_detection import (
    FILLER_RECOMMENDATION_TYPE,
    detect_filler_recommendations,
)
from editing_intelligence import (
    Recommendation,
    analyze_editing_intelligence,
    VALID_CLASSIFICATIONS,
)
from edl import (
    build_edl_document,
    edl_document_to_dict,
    validate_edl_document,
    merge_edl_documents,
    load_edl,
    save_edl,
    VALID_RECOMMENDATION_TYPES,
)


def make_transcript(segments, success=True, duration=30.0):
    """Build a transcript dict from synthetic segments."""
    return {
        "job_id": "job1",
        "source_audio": "test.wav",
        "model": "base",
        "device": "cpu",
        "language": "en",
        "language_probability": 0.99,
        "duration": duration,
        "segments": segments,
        "word_count": sum(len(s.get("words", [])) for s in segments),
        "segment_count": len(segments),
        "success": success,
        "error": None,
    }


def seg(start, end, text, words=None):
    """Build a segment dict; words default to empty (no word timestamps)."""
    return {"start": start, "end": end, "text": text, "words": words or []}


def words(*items):
    """Build a word-timestamp list from (text, start, end) tuples."""
    return [{"word": w, "start": s, "end": e} for (w, s, e) in items]


class TestBasicDetection(unittest.TestCase):
    """Unambiguous fillers with reliable timestamps are removal candidates."""

    def test_um_detected_as_potentially_removable(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "um hello there", words(("um", 0.0, 0.5), ("hello", 0.5, 1.0))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec.type, FILLER_RECOMMENDATION_TYPE)
        self.assertEqual(rec.classification, "potentially_removable")
        self.assertAlmostEqual(rec.start, 0.0, places=3)
        self.assertAlmostEqual(rec.end, 0.5, places=3)
        self.assertAlmostEqual(rec.duration, 0.5, places=3)
        self.assertIn("um", rec.reason.lower())
        self.assertGreaterEqual(rec.confidence, 0.8)
        self.assertIn(rec.classification, VALID_CLASSIFICATIONS)

    def test_all_always_fillers_detected(self):
        transcript = make_transcript([
            seg(0.0, 4.0, "um uh er", words(("um", 0.0, 0.4), ("uh", 0.5, 0.9), ("er", 1.0, 1.4))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 3)
        for rec in recs:
            self.assertEqual(rec.classification, "potentially_removable")

    def test_case_insensitive(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "UM and Uh", words(("UM", 0.0, 0.5), ("and", 0.5, 0.8), ("Uh", 0.9, 1.3))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 2)

    def test_punctuation_handled(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "um, uh.", words(("um,", 0.0, 0.5), ("uh.", 0.6, 1.0))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 2)
        self.assertEqual({r.classification for r in recs}, {"potentially_removable"})

    def test_word_boundaries_respected(self):
        # "hummus", "alike", "her" must NOT match hmm/like/er.
        transcript = make_transcript([
            seg(0.0, 4.0, "the hummus was alike to her",
                words(("the", 0.0, 0.3), ("hummus", 0.3, 0.8), ("was", 0.8, 1.0),
                      ("alike", 1.0, 1.4), ("to", 1.4, 1.6), ("her", 1.6, 2.0))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(recs, [])


class TestMultiWordPhrases(unittest.TestCase):
    """Context-dependent multi-word phrases are flagged for review."""

    def test_you_know_phrase(self):
        transcript = make_transcript([
            seg(0.0, 4.0, "you know it is fine",
                words(("you", 0.0, 0.4), ("know", 0.4, 0.8), ("it", 0.8, 1.0))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec.classification, "review_worthy")
        self.assertAlmostEqual(rec.start, 0.0, places=3)
        self.assertAlmostEqual(rec.end, 0.8, places=3)  # spans both words
        self.assertIn("you know", rec.reason.lower())

    def test_i_mean_phrase(self):
        transcript = make_transcript([
            seg(0.0, 4.0, "i mean the other one",
                words(("i", 0.0, 0.3), ("mean", 0.3, 0.7), ("the", 0.7, 1.0))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "review_worthy")
        self.assertIn("i mean", recs[0].reason.lower())

    def test_context_phrase_never_potentially_removable(self):
        transcript = make_transcript([
            seg(0.0, 4.0, "you know basically like actually hmm",
                words(("you", 0.0, 0.3), ("know", 0.3, 0.6), ("basically", 0.6, 1.0),
                      ("like", 1.0, 1.3), ("actually", 1.3, 1.7), ("hmm", 1.7, 2.0))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertTrue(recs)
        for rec in recs:
            self.assertNotEqual(rec.classification, "potentially_removable")


class TestContextSensitiveSafety(unittest.TestCase):
    """Meaningful uses of context-dependent words are not flagged."""

    def test_like_as_verb_skipped(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "i like it",
                words(("i", 0.0, 0.3), ("like", 0.3, 0.7), ("it", 0.7, 1.0))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(recs, [])

    def test_do_you_know_question_skipped(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "do you know the answer",
                words(("do", 0.0, 0.3), ("you", 0.3, 0.6), ("know", 0.6, 0.9),
                      ("the", 0.9, 1.1))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(recs, [])

    def test_i_mean_it_skipped(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "i mean it",
                words(("i", 0.0, 0.3), ("mean", 0.3, 0.7), ("it", 0.7, 1.0))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(recs, [])

    def test_like_filler_still_flagged(self):
        # "like" not after a pronoun and not before "to" -> filler (review).
        transcript = make_transcript([
            seg(0.0, 3.0, "it was like really good",
                words(("it", 0.0, 0.3), ("was", 0.3, 0.5), ("like", 0.5, 0.9),
                      ("really", 0.9, 1.2))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "review_worthy")


class TestTimestampHandling(unittest.TestCase):
    """Missing / invalid timestamps degrade safely to uncertain."""

    def test_missing_word_timestamps_uncertain(self):
        transcript = make_transcript([seg(0.0, 3.0, "well um here")])  # no words
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec.classification, "uncertain")
        self.assertNotEqual(rec.classification, "potentially_removable")
        self.assertLess(rec.confidence, 0.5)
        # Falls back to segment-level timestamps.
        self.assertAlmostEqual(rec.start, 0.0, places=3)
        self.assertAlmostEqual(rec.end, 3.0, places=3)

    def test_reversed_word_timestamps_uncertain(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "um", words(("um", 2.0, 1.0))),  # end < start
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "uncertain")

    def test_non_numeric_word_timestamps_uncertain(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "uh", words(("uh", "abc", "def"))),
        ])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "uncertain")

    def test_unplaceable_segment_skipped(self):
        # Segment with no usable timestamps at all cannot be placed safely.
        transcript = make_transcript([{"text": "um", "words": []}])
        recs = detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(recs, [])


class TestDeterminism(unittest.TestCase):
    """Identical input yields identical, stably ordered output."""

    def _transcript(self):
        return make_transcript([
            seg(0.0, 5.0, "um you know like",
                words(("um", 0.0, 0.4), ("you", 0.5, 0.8), ("know", 0.8, 1.1),
                      ("like", 1.2, 1.5))),
            seg(6.0, 9.0, "uh er",
                words(("uh", 6.0, 6.4), ("er", 6.5, 6.9))),
        ])

    def test_same_ids_and_order(self):
        r1 = detect_filler_recommendations(self._transcript(), job_id="job1")
        r2 = detect_filler_recommendations(self._transcript(), job_id="job1")
        self.assertEqual([r.id for r in r1], [r.id for r in r2])
        self.assertEqual(
            [(r.start, r.end, r.classification) for r in r1],
            [(r.start, r.end, r.classification) for r in r2],
        )

    def test_sorted_by_start(self):
        recs = detect_filler_recommendations(self._transcript(), job_id="job1")
        starts = [r.start for r in recs]
        self.assertEqual(starts, sorted(starts))


class TestTranscriptImmutability(unittest.TestCase):
    """Detection must not mutate the original transcript."""

    def test_transcript_unchanged(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "um hello", words(("um", 0.0, 0.5), ("hello", 0.5, 1.0))),
        ])
        snapshot = copy.deepcopy(transcript)
        detect_filler_recommendations(transcript, job_id="job1")
        self.assertEqual(transcript, snapshot)


class TestSettings(unittest.TestCase):
    """Detection can be disabled and capped via settings."""

    def _transcript(self):
        return make_transcript([
            seg(0.0, 3.0, "um uh er", words(("um", 0.0, 0.4), ("uh", 0.5, 0.9), ("er", 1.0, 1.4))),
        ])

    def test_disabled_via_settings(self):
        settings = {"editing_intelligence": {"filler_detection": {"enabled": False}}}
        recs = detect_filler_recommendations(self._transcript(), job_id="job1", settings=settings)
        self.assertEqual(recs, [])

    def test_max_detections_cap(self):
        settings = {"editing_intelligence": {"filler_detection": {"max_detections": 2}}}
        recs = detect_filler_recommendations(self._transcript(), job_id="job1", settings=settings)
        self.assertEqual(len(recs), 2)


class TestInvalidTranscript(unittest.TestCase):
    """Missing / failed transcripts produce no recommendations, no errors."""

    def test_none_transcript(self):
        self.assertEqual(detect_filler_recommendations(None, job_id="job1"), [])

    def test_failed_transcript(self):
        transcript = make_transcript([seg(0.0, 3.0, "um")], success=False)
        self.assertEqual(detect_filler_recommendations(transcript, job_id="job1"), [])


class TestEDLIntegration(unittest.TestCase):
    """Filler recommendations flow through the existing EDL workflow."""

    def _filler_recs(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "um here", words(("um", 0.0, 0.5), ("here", 0.5, 1.0))),
        ])
        return detect_filler_recommendations(transcript, job_id="job1")

    def test_filler_type_registered(self):
        self.assertIn(FILLER_RECOMMENDATION_TYPE, VALID_RECOMMENDATION_TYPES)

    def test_build_and_validate_edl_with_filler(self):
        recs = self._filler_recs()
        doc = build_edl_document(
            job_id="job1",
            source_video="input.mp4",
            source_duration=30.0,
            recommendations=recs,
        )
        data = edl_document_to_dict(doc)
        valid, error = validate_edl_document(data)
        self.assertTrue(valid, error)
        types = {r.type for r in doc.recommendations}
        self.assertIn(FILLER_RECOMMENDATION_TYPE, types)

    def test_filler_recommendation_has_required_fields(self):
        rec = self._filler_recs()[0]
        self.assertIsInstance(rec.id, str)
        self.assertIsInstance(rec.start, float)
        self.assertIsInstance(rec.end, float)
        self.assertIsInstance(rec.duration, float)
        self.assertGreaterEqual(rec.confidence, 0.0)
        self.assertLessEqual(rec.confidence, 1.0)
        self.assertTrue(rec.reason)
        self.assertTrue(rec.risk)
        self.assertTrue(rec.uncertainty)
        self.assertEqual(rec.review_status, "pending")

    def test_review_decision_preserved_on_merge(self):
        import tempfile
        recs = self._filler_recs()
        # Existing EDL where the filler was accepted by a human.
        accepted = Recommendation(**{**recs[0].__dict__, "review_status": "accepted"})
        existing = build_edl_document(
            job_id="job1", source_video="input.mp4", source_duration=30.0,
            recommendations=[accepted],
        )
        # Fresh analysis produces the same pending filler (same deterministic id).
        fresh = build_edl_document(
            job_id="job1", source_video="input.mp4", source_duration=30.0,
            recommendations=recs,
        )
        merged = merge_edl_documents(existing, fresh)
        self.assertEqual(len(merged.recommendations), 1)
        self.assertEqual(merged.recommendations[0].review_status, "accepted")

    def test_rejected_decision_preserved_on_merge(self):
        recs = self._filler_recs()
        rejected = Recommendation(**{**recs[0].__dict__, "review_status": "rejected"})
        existing = build_edl_document(
            job_id="job1", source_video="input.mp4", source_duration=30.0,
            recommendations=[rejected],
        )
        fresh = build_edl_document(
            job_id="job1", source_video="input.mp4", source_duration=30.0,
            recommendations=recs,
        )
        merged = merge_edl_documents(existing, fresh)
        self.assertEqual(merged.recommendations[0].review_status, "rejected")

    def test_save_load_roundtrip_with_filler(self):
        import tempfile
        recs = self._filler_recs()
        doc = build_edl_document(
            job_id="job1", source_video="input.mp4", source_duration=30.0,
            recommendations=recs,
        )
        with tempfile.TemporaryDirectory() as d:
            save_edl(doc, d)
            loaded = load_edl(d)
        self.assertEqual(loaded.recommendations[0].type, FILLER_RECOMMENDATION_TYPE)


class TestAnalyzeEditingIntelligenceIntegration(unittest.TestCase):
    """filler detection is wired into analyze_editing_intelligence."""

    def test_filler_and_silence_recommendations_coexist(self):
        transcript = make_transcript([
            seg(0.0, 2.0, "um hello", words(("um", 0.0, 0.5), ("hello", 0.6, 1.2))),
            seg(8.0, 10.0, "done", words(("done", 8.0, 8.6))),
        ])
        silence = {
            "job_id": "job1",
            "audio_path": "test.wav",
            "noise_threshold": -30.0,
            "min_silence_duration": 1.0,
            "silence_intervals": [{"start": 2.0, "end": 8.0, "duration": 6.0}],
            "total_silence_duration": 6.0,
            "silence_count": 1,
            "success": True,
            "error": None,
        }
        result = analyze_editing_intelligence(transcript, silence, job_id="job1")
        types = {r["type"] for r in result["recommendations"]}
        self.assertIn(FILLER_RECOMMENDATION_TYPE, types)
        # The silence recommendation is preserved (not dropped by filler merge).
        self.assertTrue(any(r["type"] in ("pause_analysis", "speech_gap_analysis")
                            for r in result["recommendations"]))

    def test_no_filler_transcript_unchanged_behavior(self):
        # Transcript with no fillers yields no filler recommendations.
        transcript = make_transcript([
            seg(0.0, 2.0, "hello world", words(("hello", 0.0, 0.5), ("world", 0.5, 1.0))),
        ])
        result = analyze_editing_intelligence(transcript, None, job_id="job1")
        types = {r["type"] for r in result["recommendations"]}
        self.assertNotIn(FILLER_RECOMMENDATION_TYPE, types)


if __name__ == "__main__":
    unittest.main()