"""Tests for Phase 5.3 - Context-Aware Editing Intelligence (enrich-only).

All tests use synthetic transcript/silence data (no real media, no pipeline
run, no database or EDL files touched). They verify that context enrichment
never changes pause classification/confidence/IDs, only enriches
reason/risk/uncertainty, avoids false positives, is deterministic, and
integrates with the EDL and coexists with Phase 5.1/5.2.
"""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from context_analysis import enrich_pause_context, CONTINUATION_WORDS
from editing_intelligence import (
    Recommendation,
    analyze_editing_intelligence,
    analyze_silence_intervals,
    classify_pause,
)
from filler_detection import FILLER_RECOMMENDATION_TYPE
from repetition_detection import REPETITION_RECOMMENDATION_TYPE
from edl import (
    build_edl_document,
    edl_document_to_dict,
    validate_edl_document,
    merge_edl_documents,
    load_edl,
    save_edl,
)


def make_transcript(segments, success=True, duration=30.0):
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


def make_silence(intervals, success=True):
    fixed = []
    for i in intervals:
        d = dict(i)
        if "duration" not in d:
            d["duration"] = d["end"] - d["start"]
        fixed.append(d)
    return {
        "job_id": "job1",
        "audio_path": "test.wav",
        "noise_threshold": -30.0,
        "min_silence_duration": 1.0,
        "silence_intervals": fixed,
        "total_silence_duration": sum(i["duration"] for i in fixed),
        "silence_count": len(fixed),
        "success": success,
        "error": None,
    }


class TestEnrichUnit(unittest.TestCase):
    """Unit tests for context_analysis.enrich_pause_context."""

    def test_continuation_word_detected(self):
        segs = [seg(0, 2, "it works"), seg(4, 6, "because we tried")]
        out = enrich_pause_context(segs, 2.0, 4.0, False, False)
        self.assertTrue(out["features"]["continuation_after"])
        self.assertIn("because", out["note"])
        self.assertIsNotNone(out["risk"])

    def test_fragment_before_detected(self):
        segs = [seg(0, 2, "we should"), seg(4, 6, "go now")]
        out = enrich_pause_context(segs, 2.0, 4.0, False, False)
        self.assertTrue(out["features"]["fragment_before"])
        self.assertIn("should", out["note"])

    def test_mid_sentence_detected(self):
        segs = [seg(0, 2, "we were working"), seg(4, 6, "report is ready")]
        out = enrich_pause_context(segs, 2.0, 4.0, False, False)
        self.assertTrue(out["features"]["mid_sentence"])
        self.assertIn("mid-sentence", out["note"])

    def test_word_boundary_the_vs_theory(self):
        segs = [seg(0, 2, "it works"), seg(4, 6, "theory is good")]
        out = enrich_pause_context(segs, 2.0, 4.0, False, False)
        self.assertFalse(out["features"]["continuation_after"])
        self.assertNotIn("theory", out["note"])
        self.assertNotIn("dependent word", (out["risk"] or ""))

    def test_no_notable_context(self):
        segs = [seg(0, 2, "Done."), seg(4, 6, "Next one.")]
        out = enrich_pause_context(segs, 2.0, 4.0, True, True)
        self.assertEqual(out["note"], "")
        self.assertIsNone(out["risk"])
        self.assertIsNone(out["uncertainty"])

    def test_continuation_words_are_lowercase(self):
        # The set is normalized lowercase for case-insensitive matching.
        self.assertIn("because", CONTINUATION_WORDS)
        self.assertIn("the", CONTINUATION_WORDS)


class TestEnrichOnlyClassificationStable(unittest.TestCase):
    """Enrichment must not change classification, confidence, or IDs."""

    def _analyze(self, context_enrichment):
        transcript = make_transcript([
            seg(0, 2, "we were working"),
            seg(4, 6, "report is ready"),
        ])
        silence = make_silence([{"start": 2.0, "end": 4.0}])
        return analyze_silence_intervals(
            transcript, silence, job_id="job1",
            context_enrichment=context_enrichment,
        )

    def test_classification_and_ids_unchanged(self):
        on = self._analyze(True)
        off = self._analyze(False)
        self.assertEqual(
            [(r.classification, r.confidence, r.id) for r in on],
            [(r.classification, r.confidence, r.id) for r in off],
        )

    def test_risk_enriched_when_on(self):
        on = self._analyze(True)
        off = self._analyze(False)
        self.assertIn("mid-sentence", on[0].risk.lower())
        self.assertNotIn("mid-sentence", off[0].risk.lower())

    def test_reason_enriched_when_on(self):
        on = self._analyze(True)
        off = self._analyze(False)
        self.assertIn("Context:", on[0].reason)
        self.assertNotIn("Context:", off[0].reason)


class TestPauseScenarios(unittest.TestCase):
    """Context-aware risk/uncertainty for representative pause scenarios."""

    def _first(self, transcript, silence):
        recs = analyze_silence_intervals(transcript, silence, job_id="job1")
        return recs[0]

    def test_mid_sentence_pause(self):
        rec = self._first(
            make_transcript([seg(0, 2, "we were working"), seg(4, 6, "report is ready")]),
            make_silence([{"start": 2.0, "end": 4.0}]),
        )
        self.assertEqual(rec.classification, "review_worthy")
        self.assertIn("mid-sentence", rec.risk.lower())

    def test_pause_before_continuation_word(self):
        rec = self._first(
            make_transcript([seg(0, 2, "it works"), seg(4, 6, "because we tried")]),
            make_silence([{"start": 2.0, "end": 4.0}]),
        )
        self.assertIn("because", rec.risk.lower())
        self.assertIn("dependent", rec.uncertainty.lower())

    def test_fragment_before_pause(self):
        rec = self._first(
            make_transcript([seg(0, 2, "we should"), seg(4, 6, "go now")]),
            make_silence([{"start": 2.0, "end": 4.0}]),
        )
        self.assertIn("should", rec.risk.lower())

    def test_long_pause_between_sentences_removable(self):
        rec = self._first(
            make_transcript([seg(0, 2, "First sentence."), seg(8, 10, "Second one.")]),
            make_silence([{"start": 2.0, "end": 8.0}]),
        )
        self.assertEqual(rec.classification, "potentially_removable")
        self.assertNotIn("mid-sentence", rec.risk.lower())


class TestFalsePositives(unittest.TestCase):
    """Enrichment must not create false positives or duplicate detectors."""

    def _first(self, transcript, silence):
        recs = analyze_silence_intervals(transcript, silence, job_id="job1")
        return recs[0]

    def test_genuine_boundary_pause_not_flagged_risky(self):
        recs = analyze_silence_intervals(
            make_transcript([seg(0, 2, "It is done."), seg(8, 10, "Next thing.")]),
            make_silence([{"start": 2.0, "end": 8.0}]),
            job_id="job1",
        )
        rec = recs[0]
        self.assertEqual(rec.classification, "potentially_removable")
        self.assertNotIn("dependent word", rec.risk.lower())
        self.assertNotIn("mid-sentence", rec.risk.lower())

    def test_theory_not_treated_as_the(self):
        rec = self._first(
            make_transcript([seg(0, 2, "it works"), seg(4, 6, "theory is good")]),
            make_silence([{"start": 2.0, "end": 4.0}]),
        )
        self.assertNotIn("dependent word", rec.risk.lower())

    def test_no_filler_or_repetition_types_emitted(self):
        result = analyze_editing_intelligence(
            make_transcript([seg(0, 2, "we were working"), seg(8, 10, "report ready")]),
            make_silence([{"start": 2.0, "end": 8.0}]),
            job_id="job1",
        )
        types = {r["type"] for r in result["recommendations"]}
        self.assertNotIn(FILLER_RECOMMENDATION_TYPE, types)
        self.assertNotIn(REPETITION_RECOMMENDATION_TYPE, types)
        self.assertTrue(types.issubset({"pause_analysis", "speech_gap_analysis"}))

    def test_short_mid_pause_not_potentially_removable(self):
        rec = self._first(
            make_transcript([seg(0, 2, "we were working"), seg(3.5, 6, "report is ready")]),
            make_silence([{"start": 2.0, "end": 3.5}]),
        )
        self.assertNotEqual(rec.classification, "potentially_removable")


class TestDeterminismAndImmutability(unittest.TestCase):
    def _inputs(self):
        transcript = make_transcript([
            seg(0, 2, "we were working"),
            seg(4, 6, "because we tried"),
            seg(8, 10, "we should"),
            seg(12, 14, "go now"),
        ])
        silence = make_silence([
            {"start": 2.0, "end": 4.0},
            {"start": 6.0, "end": 8.0},
            {"start": 10.0, "end": 12.0},
        ])
        return transcript, silence

    def test_deterministic_ids_and_order(self):
        t1, s1 = self._inputs()
        t2, s2 = self._inputs()
        r1 = analyze_silence_intervals(t1, s1, job_id="job1")
        r2 = analyze_silence_intervals(t2, s2, job_id="job1")
        self.assertEqual([r.id for r in r1], [r.id for r in r2])
        self.assertEqual(
            [(r.start, r.classification, r.risk) for r in r1],
            [(r.start, r.classification, r.risk) for r in r2],
        )

    def test_transcript_immutable(self):
        transcript, silence = self._inputs()
        snap_t = copy.deepcopy(transcript)
        snap_s = copy.deepcopy(silence)
        analyze_silence_intervals(transcript, silence, job_id="job1")
        self.assertEqual(transcript, snap_t)
        self.assertEqual(silence, snap_s)


class TestSettingsToggle(unittest.TestCase):
    def _result(self, enabled):
        settings = {"editing_intelligence": {"context_enrichment": {"enabled": enabled}}}
        return analyze_editing_intelligence(
            make_transcript([seg(0, 2, "we were working"), seg(4, 6, "report is ready")]),
            make_silence([{"start": 2.0, "end": 4.0}]),
            settings=settings,
            job_id="job1",
        )

    def test_disabled_skips_enrichment(self):
        result = self._result(False)
        rec = result["recommendations"][0]
        self.assertNotIn("mid-sentence", rec["risk"].lower())

    def test_enabled_applies_enrichment(self):
        result = self._result(True)
        rec = result["recommendations"][0]
        self.assertIn("mid-sentence", rec["risk"].lower())


class TestMissingTimestamps(unittest.TestCase):
    def test_malformed_interval_skipped(self):
        # Single-segment transcript: the malformed interval is skipped by the
        # pause loop (the separate speech-gap coverage loop is not entered).
        silence = make_silence([{"start": "bad", "end": 4.0, "duration": 2.0}])
        recs = analyze_silence_intervals(
            make_transcript([seg(0, 2, "we were working")]),
            silence,
            job_id="job1",
        )
        self.assertEqual(recs, [])

    def test_no_transcript_no_crash(self):
        # A valid silence interval with no transcript still yields a safe
        # (uncertain) recommendation rather than raising.
        recs = analyze_silence_intervals(
            None, make_silence([{"start": 2.0, "end": 4.0}]), job_id="job1",
        )
        self.assertIsInstance(recs, list)
        for rec in recs:
            self.assertEqual(rec.classification, "uncertain")


class TestEDLIntegration(unittest.TestCase):
    def _recs(self):
        return analyze_silence_intervals(
            make_transcript([seg(0, 2, "we were working"), seg(4, 6, "report is ready")]),
            make_silence([{"start": 2.0, "end": 4.0}]),
            job_id="job1",
        )

    def test_build_and_validate(self):
        doc = build_edl_document(
            job_id="job1", source_video="input.mp4", source_duration=30.0,
            recommendations=self._recs(),
        )
        valid, error = validate_edl_document(edl_document_to_dict(doc))
        self.assertTrue(valid, error)

    def test_accepted_decision_preserved(self):
        recs = self._recs()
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
        recs = self._recs()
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
            recommendations=self._recs(),
        )
        with tempfile.TemporaryDirectory() as d:
            save_edl(doc, d)
            loaded = load_edl(d)
        self.assertEqual(loaded.recommendations[0].type, "pause_analysis")


class TestCoexistence(unittest.TestCase):
    def test_pause_filler_repetition_coexist(self):
        transcript = make_transcript([
            seg(0.0, 2.0, "um i i",
                words(("um", 0.0, 0.4), ("i", 0.5, 0.8), ("i", 0.8, 1.1))),
            seg(8.0, 10.0, "done", words(("done", 8.0, 8.6))),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])
        result = analyze_editing_intelligence(transcript, silence, job_id="job1")
        types = {r["type"] for r in result["recommendations"]}
        self.assertIn("pause_analysis", types)
        self.assertIn(FILLER_RECOMMENDATION_TYPE, types)
        self.assertIn(REPETITION_RECOMMENDATION_TYPE, types)
        # No overlapping recommendation spans.
        spans = sorted((r["start"], r["end"]) for r in result["recommendations"])
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            self.assertLessEqual(e1, s2 + 1e-6)


if __name__ == "__main__":
    unittest.main()