"""Tests for Phase 5.2 - Repetition and Self-Correction Detection.

All tests use synthetic transcript data (no real media, no pipeline run, no
database or EDL files touched). They verify conservative detection, timestamp
handling, determinism, EDL integration, and coexistence with Phase 5.1.
"""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from repetition_detection import (
    REPETITION_RECOMMENDATION_TYPE,
    detect_repetition_recommendations,
)
from filler_detection import FILLER_RECOMMENDATION_TYPE, detect_filler_recommendations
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
    return {"start": start, "end": end, "text": text, "words": words or []}


def words(*items):
    return [{"word": w, "start": s, "end": e} for (w, s, e) in items]


class TestRepeatedWords(unittest.TestCase):
    """Immediate repeated words."""

    def test_repeated_pronoun_potentially_removable(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "I, I think this is correct",
                words(("I,", 0.0, 0.4), ("I", 0.5, 0.8), ("think", 0.8, 1.2))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec.type, REPETITION_RECOMMENDATION_TYPE)
        self.assertEqual(rec.classification, "potentially_removable")
        self.assertAlmostEqual(rec.start, 0.0, places=3)
        self.assertAlmostEqual(rec.end, 0.4, places=3)
        self.assertIn("i", rec.reason.lower())
        self.assertGreaterEqual(rec.confidence, 0.8)

    def test_repeated_article_potentially_removable(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "the the result was wrong",
                words(("the", 0.0, 0.3), ("the", 0.4, 0.7), ("result", 0.7, 1.1))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "potentially_removable")

    def test_repeated_content_word_review_worthy(self):
        # "very very good" is emphasis/meaningful -> review only, never auto.
        transcript = make_transcript([
            seg(0.0, 3.0, "very very good",
                words(("very", 0.0, 0.4), ("very", 0.5, 0.9), ("good", 0.9, 1.2))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "review_worthy")


class TestRepeatedPhrases(unittest.TestCase):
    """Repeated short phrases / fragments."""

    def test_repeated_phrase_review_worthy(self):
        transcript = make_transcript([
            seg(0.0, 6.0, "we need to we need to do this",
                words(("we", 0.0, 0.3), ("need", 0.3, 0.6), ("to", 0.6, 0.8),
                      ("we", 0.9, 1.2), ("need", 1.2, 1.5), ("to", 1.5, 1.7),
                      ("do", 1.8, 2.0), ("this", 2.0, 2.3))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec.classification, "review_worthy")
        # Span covers the first (abandoned) phrase only.
        self.assertAlmostEqual(rec.start, 0.0, places=3)
        self.assertAlmostEqual(rec.end, 0.8, places=3)
        self.assertIn("we need to", rec.reason.lower())

    def test_repeated_two_token_fragment(self):
        transcript = make_transcript([
            seg(0.0, 5.0, "i was i was going to say",
                words(("i", 0.0, 0.2), ("was", 0.2, 0.5),
                      ("i", 0.6, 0.8), ("was", 0.8, 1.1),
                      ("going", 1.1, 1.4), ("to", 1.4, 1.6), ("say", 1.6, 2.0))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "review_worthy")

    def test_phrase_never_potentially_removable(self):
        transcript = make_transcript([
            seg(0.0, 5.0, "the result the result was wrong",
                words(("the", 0.0, 0.3), ("result", 0.3, 0.7),
                      ("the", 0.8, 1.1), ("result", 1.1, 1.5),
                      ("was", 1.5, 1.8), ("wrong", 1.8, 2.1))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertTrue(recs)
        for rec in recs:
            self.assertNotEqual(rec.classification, "potentially_removable")


class TestSelfCorrections(unittest.TestCase):
    """Obvious self-corrections such as "Monday, no, Tuesday"."""

    def test_monday_no_tuesday(self):
        transcript = make_transcript([
            seg(0.0, 4.0, "monday no tuesday",
                words(("monday", 0.0, 0.5), ("no", 0.6, 0.9), ("tuesday", 1.0, 1.5))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec.classification, "review_worthy")
        # Redundant span is the abandoned word + marker ("monday no").
        self.assertAlmostEqual(rec.start, 0.0, places=3)
        self.assertAlmostEqual(rec.end, 0.9, places=3)
        self.assertIn("self-correction", rec.reason.lower())

    def test_correction_never_potentially_removable(self):
        transcript = make_transcript([
            seg(0.0, 4.0, "wait no go", words(("wait", 0.0, 0.3), ("no", 0.4, 0.7), ("go", 0.8, 1.0))),
        ])
        # "wait" is a marker, so the pattern is marker-first; ensure no auto flag.
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        for rec in recs:
            self.assertNotEqual(rec.classification, "potentially_removable")


class TestFalsePositives(unittest.TestCase):
    """Meaningful repetition / normal structure must not be flagged as removable."""

    def test_that_that_ignored(self):
        transcript = make_transcript([
            seg(0.0, 4.0, "i know that that is true",
                words(("i", 0.0, 0.3), ("know", 0.3, 0.6), ("that", 0.6, 0.9),
                      ("that", 0.9, 1.2), ("is", 1.2, 1.4))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(recs, [])

    def test_had_had_ignored(self):
        transcript = make_transcript([
            seg(0.0, 4.0, "he had had enough",
                words(("he", 0.0, 0.3), ("had", 0.3, 0.6), ("had", 0.6, 0.9),
                      ("enough", 0.9, 1.2))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(recs, [])

    def test_normal_sentence_no_repeat(self):
        transcript = make_transcript([
            seg(0.0, 4.0, "this is a normal sentence",
                words(("this", 0.0, 0.3), ("is", 0.3, 0.5), ("a", 0.5, 0.6),
                      ("normal", 0.6, 1.0), ("sentence", 1.0, 1.5))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(recs, [])

    def test_emphasis_not_auto_removable(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "no no no",
                words(("no", 0.0, 0.4), ("no", 0.4, 0.8), ("no", 0.8, 1.2))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertTrue(recs)
        for rec in recs:
            self.assertNotEqual(rec.classification, "potentially_removable")


class TestBoundariesAndPunctuation(unittest.TestCase):
    """Capitalization, punctuation, and whole-word matching."""

    def test_capitalization_and_punctuation(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "The, the result",
                words(("The,", 0.0, 0.4), ("the", 0.5, 0.8), ("result", 0.8, 1.2))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "potentially_removable")

    def test_word_boundaries_respected(self):
        # "a area" must not be treated as a repeated "a".
        transcript = make_transcript([
            seg(0.0, 3.0, "a area",
                words(("a", 0.0, 0.3), ("area", 0.3, 0.8))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(recs, [])


class TestTimestampHandling(unittest.TestCase):
    """Missing / malformed timestamps degrade safely to uncertain."""

    def test_missing_word_timestamps_uncertain(self):
        transcript = make_transcript([seg(0.0, 3.0, "i i think")])  # no words
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec.classification, "uncertain")
        self.assertNotEqual(rec.classification, "potentially_removable")
        self.assertAlmostEqual(rec.start, 0.0, places=3)
        self.assertAlmostEqual(rec.end, 3.0, places=3)

    def test_malformed_word_timestamps_uncertain(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "the the", words(("the", "x", "y"), ("the", 2.0, 1.0))),
        ])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "uncertain")

    def test_unplaceable_segment_skipped(self):
        transcript = make_transcript([{"text": "i i", "words": []}])
        recs = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(recs, [])


class TestDeterminism(unittest.TestCase):
    def _transcript(self):
        return make_transcript([
            seg(0.0, 5.0, "i i we need to we need to",
                words(("i", 0.0, 0.3), ("i", 0.3, 0.6),
                      ("we", 0.7, 0.9), ("need", 0.9, 1.1), ("to", 1.1, 1.3),
                      ("we", 1.4, 1.6), ("need", 1.6, 1.8), ("to", 1.8, 2.0))),
        ])

    def test_same_ids_and_order(self):
        r1 = detect_repetition_recommendations(self._transcript(), job_id="job1")
        r2 = detect_repetition_recommendations(self._transcript(), job_id="job1")
        self.assertEqual([r.id for r in r1], [r.id for r in r2])

    def test_sorted_by_start(self):
        recs = detect_repetition_recommendations(self._transcript(), job_id="job1")
        starts = [r.start for r in recs]
        self.assertEqual(starts, sorted(starts))


class TestTranscriptImmutability(unittest.TestCase):
    def test_transcript_unchanged(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "i i think", words(("i", 0.0, 0.3), ("i", 0.3, 0.6))),
        ])
        snapshot = copy.deepcopy(transcript)
        detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(transcript, snapshot)


class TestSettings(unittest.TestCase):
    def _transcript(self):
        return make_transcript([
            seg(0.0, 3.0, "i i we we", words(("i", 0.0, 0.3), ("i", 0.3, 0.6),
                                               ("we", 0.7, 0.9), ("we", 0.9, 1.1))),
        ])

    def test_disabled_via_settings(self):
        settings = {"editing_intelligence": {"repetition_detection": {"enabled": False}}}
        recs = detect_repetition_recommendations(self._transcript(), job_id="job1", settings=settings)
        self.assertEqual(recs, [])

    def test_max_detections_cap(self):
        settings = {"editing_intelligence": {"repetition_detection": {"max_detections": 1}}}
        recs = detect_repetition_recommendations(self._transcript(), job_id="job1", settings=settings)
        self.assertEqual(len(recs), 1)


class TestInvalidTranscript(unittest.TestCase):
    def test_none_transcript(self):
        self.assertEqual(detect_repetition_recommendations(None, job_id="job1"), [])

    def test_failed_transcript(self):
        transcript = make_transcript([seg(0.0, 3.0, "i i")], success=False)
        self.assertEqual(detect_repetition_recommendations(transcript, job_id="job1"), [])


class TestEDLIntegration(unittest.TestCase):
    def _reps(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "i i think", words(("i", 0.0, 0.4), ("i", 0.5, 0.8), ("think", 0.8, 1.2))),
        ])
        return detect_repetition_recommendations(transcript, job_id="job1")

    def test_repetition_type_registered(self):
        self.assertIn(REPETITION_RECOMMENDATION_TYPE, VALID_RECOMMENDATION_TYPES)

    def test_build_and_validate_edl_with_repetition(self):
        recs = self._reps()
        doc = build_edl_document(
            job_id="job1", source_video="input.mp4", source_duration=30.0,
            recommendations=recs,
        )
        data = edl_document_to_dict(doc)
        valid, error = validate_edl_document(data)
        self.assertTrue(valid, error)
        self.assertIn(REPETITION_RECOMMENDATION_TYPE, {r.type for r in doc.recommendations})

    def test_required_fields(self):
        rec = self._reps()[0]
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
        self.assertIn(rec.classification, VALID_CLASSIFICATIONS)

    def test_accepted_decision_preserved(self):
        recs = self._reps()
        accepted = Recommendation(**{**recs[0].__dict__, "review_status": "accepted"})
        existing = build_edl_document(
            job_id="job1", source_video="input.mp4", source_duration=30.0,
            recommendations=[accepted],
        )
        fresh = build_edl_document(
            job_id="job1", source_video="input.mp4", source_duration=30.0,
            recommendations=recs,
        )
        merged = merge_edl_documents(existing, fresh)
        self.assertEqual(merged.recommendations[0].review_status, "accepted")

    def test_rejected_decision_preserved(self):
        recs = self._reps()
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

    def test_save_load_roundtrip(self):
        import tempfile
        doc = build_edl_document(
            job_id="job1", source_video="input.mp4", source_duration=30.0,
            recommendations=self._reps(),
        )
        with tempfile.TemporaryDirectory() as d:
            save_edl(doc, d)
            loaded = load_edl(d)
        self.assertEqual(loaded.recommendations[0].type, REPETITION_RECOMMENDATION_TYPE)


class TestCoexistenceWithFiller(unittest.TestCase):
    """Repetition detection coexists with filler detection and pauses."""

    def test_filler_and_repetition_coexist(self):
        transcript = make_transcript([
            seg(0.0, 4.0, "um i i think",
                words(("um", 0.0, 0.4), ("i", 0.5, 0.8), ("i", 0.8, 1.1),
                      ("think", 1.1, 1.5))),
        ])
        filler = detect_filler_recommendations(transcript, job_id="job1")
        rep = detect_repetition_recommendations(transcript, job_id="job1")
        self.assertEqual(len(filler), 1)
        self.assertEqual(len(rep), 1)
        # Non-overlapping spans (filler "um" then repeated "i").
        self.assertLessEqual(filler[0].end, rep[0].start + 1e-6)

    def test_analyze_includes_all_types(self):
        transcript = make_transcript([
            seg(0.0, 2.0, "um i i", words(("um", 0.0, 0.4), ("i", 0.5, 0.8), ("i", 0.8, 1.1))),
            seg(8.0, 10.0, "done", words(("done", 8.0, 8.6))),
        ])
        silence = {
            "job_id": "job1", "audio_path": "test.wav", "noise_threshold": -30.0,
            "min_silence_duration": 1.0,
            "silence_intervals": [{"start": 2.0, "end": 8.0, "duration": 6.0}],
            "total_silence_duration": 6.0, "silence_count": 1,
            "success": True, "error": None,
        }
        result = analyze_editing_intelligence(transcript, silence, job_id="job1")
        types = {r["type"] for r in result["recommendations"]}
        self.assertIn(FILLER_RECOMMENDATION_TYPE, types)
        self.assertIn(REPETITION_RECOMMENDATION_TYPE, types)
        self.assertTrue(any(r["type"] in ("pause_analysis", "speech_gap_analysis")
                            for r in result["recommendations"]))

    def test_no_repetition_transcript_unchanged(self):
        transcript = make_transcript([
            seg(0.0, 2.0, "hello world", words(("hello", 0.0, 0.5), ("world", 0.5, 1.0))),
        ])
        result = analyze_editing_intelligence(transcript, None, job_id="job1")
        types = {r["type"] for r in result["recommendations"]}
        self.assertNotIn(REPETITION_RECOMMENDATION_TYPE, types)


class TestRequestedExamples(unittest.TestCase):
    """The exact example sentences from the Phase 5.2 request."""

    def _detect(self, text, words_):
        transcript = make_transcript([seg(0.0, 5.0, text, words(*words_))])
        return detect_repetition_recommendations(transcript, job_id="job1")

    def test_repeated_pronoun_i_i(self):
        recs = self._detect("I, I want to go.", [
            ("I,", 0.0, 0.4), ("I", 0.5, 0.8), ("want", 0.8, 1.2),
            ("to", 1.2, 1.4), ("go", 1.4, 1.7),
        ])
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "potentially_removable")

    def test_repeated_phrase_we_need(self):
        recs = self._detect("We need, we need to fix this.", [
            ("We", 0.0, 0.3), ("need,", 0.3, 0.7), ("we", 0.8, 1.1),
            ("need", 1.1, 1.5), ("to", 1.5, 1.7), ("fix", 1.7, 2.0),
            ("this", 2.0, 2.3),
        ])
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "review_worthy")

    def test_repeated_phrase_it_is(self):
        recs = self._detect("It is, it is working.", [
            ("It", 0.0, 0.3), ("is,", 0.3, 0.6), ("it", 0.7, 1.0),
            ("is", 1.0, 1.3), ("working", 1.3, 1.8),
        ])
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "review_worthy")

    def test_repeated_word_is_is(self):
        recs = self._detect("The project is is ready.", [
            ("The", 0.0, 0.3), ("project", 0.3, 0.8), ("is", 0.8, 1.1),
            ("is", 1.1, 1.4), ("ready", 1.4, 1.8),
        ])
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "potentially_removable")

    def test_repeated_phrase_to_the(self):
        recs = self._detect("I went to the, to the office.", [
            ("I", 0.0, 0.2), ("went", 0.2, 0.5), ("to", 0.5, 0.7),
            ("the,", 0.7, 1.0), ("to", 1.0, 1.2), ("the", 1.2, 1.5),
            ("office", 1.5, 2.0),
        ])
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].classification, "review_worthy")


if __name__ == "__main__":
    unittest.main()