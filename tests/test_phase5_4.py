"""Tests for Phase 5.4 - Meaningful Speech & Pause Protection.

All tests use synthetic transcript/silence data (no real media, no pipeline
run, no database or EDL files touched). They verify conservative protection
rules, downgrade/annotation behavior, settings, EDL edit-plan eligibility,
regeneration/merge safety, coexistence with Phase 5.1/5.2, and regression of
Phase 5.1-5.3 behavior.
"""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from protection_detection import assess_protection
from editing_intelligence import (
    Recommendation,
    analyze_editing_intelligence,
    analyze_silence_intervals,
)
from edl import (
    build_edl_document,
    edl_document_to_dict,
    validate_edl_document,
    merge_edl_documents,
    build_edit_plan,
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


def settings_protection(enabled):
    return {"editing_intelligence": {"protection": {"enabled": enabled}}}


class TestProtectionUnit(unittest.TestCase):
    """Unit tests for protection_detection.assess_protection."""

    def _assess(self, segments, start, end, duration, before_boundary=False,
                after_boundary=False, classification="review_worthy"):
        return assess_protection(
            segments, start, end, duration, classification,
            before_boundary, after_boundary,
        )

    # --- R1: continuation ---
    def test_continuation_before_dependent_word_protected(self):
        segs = [seg(0, 2, "it works"), seg(4, 6, "because we tried")]
        out = self._assess(segs, 2.0, 4.0, 2.0, False, False)
        self.assertTrue(out["protected"])
        self.assertIn("because", out["reasons"][0])
        self.assertIsNotNone(out["risk"])

    def test_continuation_at_sentence_boundary_not_protected(self):
        # "Because" starts a new sentence after a boundary: not a dependent
        # continuation of the prior clause.
        segs = [seg(0, 2, "It is done."), seg(4, 6, "Because we tried")]
        out = self._assess(segs, 2.0, 4.0, 2.0, True, True)
        self.assertFalse(out["protected"])

    def test_generic_the_alone_not_protected(self):
        # Generic article at a sentence boundary must not independently protect.
        segs = [seg(0, 2, "Done."), seg(4, 6, "the result")]
        out = self._assess(segs, 2.0, 4.0, 2.0, True, True)
        self.assertFalse(out["protected"])

    def test_generic_is_alone_not_protected(self):
        segs = [seg(0, 2, "Done."), seg(4, 6, "is good")]
        out = self._assess(segs, 2.0, 4.0, 2.0, True, True)
        self.assertFalse(out["protected"])

    # --- R2: fragment ---
    def test_dangling_fragment_before_protected(self):
        segs = [seg(0, 2, "we should"), seg(4, 6, "go now")]
        out = self._assess(segs, 2.0, 4.0, 2.0, False, False)
        self.assertTrue(out["protected"])
        self.assertIn("should", out["reasons"][0])

    def test_fragment_requires_context_not_punctuation_alone(self):
        # Preceding speech ends with terminal punctuation: not a fragment.
        segs = [seg(0, 2, "We want the result."), seg(4, 6, "go now")]
        out = self._assess(segs, 2.0, 4.0, 2.0, True, False)
        self.assertFalse(out["protected"])

    # --- R3: mid-sentence ---
    def test_mid_sentence_alone_annotated_not_downgraded(self):
        segs = [seg(0, 2, "we were working"), seg(4, 6, "report is ready")]
        out = self._assess(segs, 2.0, 4.0, 2.0, False, False)
        self.assertFalse(out["protected"])
        self.assertTrue(any("mid-sentence" in r for r in out["reasons"]))

    def test_mid_sentence_with_weak_continuation_protected(self):
        segs = [seg(0, 2, "we were working"), seg(4, 6, "the report")]
        out = self._assess(segs, 2.0, 4.0, 2.0, False, False)
        self.assertTrue(out["protected"])

    # --- R4: emphasis ---
    def test_emphasis_with_punctuation_and_mid_sentence_protected(self):
        segs = [seg(0, 2, "we were really!"), seg(4, 6, "report is ready")]
        out = self._assess(segs, 2.0, 4.0, 2.0, False, False)
        self.assertTrue(out["protected"])

    def test_emphasis_word_without_punctuation_not_protected(self):
        segs = [seg(0, 2, "we were really"), seg(4, 6, "report is ready")]
        out = self._assess(segs, 2.0, 4.0, 2.0, False, False)
        self.assertFalse(out["protected"])

    # --- R5: negation / contrast ---
    def test_negation_with_mid_sentence_protected(self):
        segs = [seg(0, 2, "this is not"), seg(4, 6, "but that")]
        out = self._assess(segs, 2.0, 4.0, 2.0, False, False)
        self.assertTrue(out["protected"])

    def test_negation_alone_at_boundary_not_protected(self):
        segs = [seg(0, 2, "It is not."), seg(4, 6, "next")]
        out = self._assess(segs, 2.0, 4.0, 2.0, True, True)
        self.assertFalse(out["protected"])

    # --- R6: unnatural transition ---
    def test_fragment_to_new_sentence_transition_protected(self):
        # Incomplete fragment (no boundary before) followed by new sentence.
        segs = [seg(0, 2, "we were working"), seg(4, 6, "Go now")]
        out = self._assess(segs, 2.0, 4.0, 2.0, False, True)
        self.assertTrue(out["protected"])
        self.assertIn("unnatural", out["risk"].lower())

    def test_sentence_to_sentence_not_unnatural(self):
        segs = [seg(0, 2, "It is done."), seg(4, 6, "Next thing.")]
        out = self._assess(segs, 2.0, 4.0, 2.0, True, True)
        self.assertFalse(out["protected"])

    # --- Safety / edge cases ---
    def test_no_segments_safe(self):
        out = assess_protection([], 2.0, 4.0, 2.0, "potentially_removable", False, False)
        self.assertFalse(out["protected"])
        self.assertEqual(out["reasons"], [])
        self.assertIsNone(out["risk"])

    def test_malformed_segment_safe(self):
        segs = [{"text": None}, {"start": 4, "end": 6, "text": 123}]
        out = assess_protection(segs, 2.0, 4.0, 2.0, "potentially_removable", False, False)
        self.assertIsInstance(out["protected"], bool)

    def test_deterministic(self):
        segs = [seg(0, 2, "we should"), seg(4, 6, "go now")]
        a = assess_protection(segs, 2.0, 4.0, 2.0, "review_worthy", False, False)
        b = assess_protection(segs, 2.0, 4.0, 2.0, "review_worthy", False, False)
        self.assertEqual(a, b)

    def test_immutable_input(self):
        segs = [seg(0, 2, "we should"), seg(4, 6, "go now")]
        snap = copy.deepcopy(segs)
        assess_protection(segs, 2.0, 4.0, 2.0, "review_worthy", False, False)
        self.assertEqual(segs, snap)


class TestProtectionIntegration(unittest.TestCase):
    """Protection wired into analyze_silence_intervals / analyze_editing_intelligence."""

    def _first(self, transcript, silence, **kwargs):
        return analyze_silence_intervals(
            transcript, silence, job_id="job1", **kwargs
        )[0]

    def test_sentence_boundary_long_pause_stays_removable(self):
        rec = self._first(
            make_transcript([seg(0, 2, "First sentence."), seg(8, 10, "Second one.")]),
            make_silence([{"start": 2.0, "end": 8.0}]),
        )
        self.assertEqual(rec.classification, "potentially_removable")
        self.assertFalse(rec.protected)

    def test_pause_before_continuation_downgraded(self):
        # Long speech gap before "because": initially potentially_removable,
        # protected -> downgraded to review_worthy.
        transcript = make_transcript([
            seg(0, 2, "we were working"),
            seg(8, 10, "because we tried"),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])
        rec = self._first(transcript, silence)
        self.assertEqual(rec.classification, "review_worthy")
        self.assertTrue(rec.protected)
        self.assertIn("because", rec.reason.lower())
        self.assertLessEqual(rec.confidence, 0.5)
        self.assertIsNotNone(rec.risk)

    def test_protection_reason_annotated_without_downgrade_when_already_review_worthy(self):
        transcript = make_transcript([
            seg(0, 2, "we were working"),
            seg(4, 6, "because we tried"),
        ])
        silence = make_silence([{"start": 2.0, "end": 4.0}])
        rec = self._first(transcript, silence)
        self.assertEqual(rec.classification, "review_worthy")
        self.assertTrue(rec.protected)
        self.assertIn("Protected:", rec.reason)

    def test_disabled_protection_no_downgrade(self):
        transcript = make_transcript([
            seg(0, 2, "we were working"),
            seg(8, 10, "because we tried"),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])
        rec = self._first(
            transcript, silence,
            protection_enabled=False,
        )
        self.assertEqual(rec.classification, "potentially_removable")
        self.assertFalse(rec.protected)

    def test_disabled_via_settings(self):
        transcript = make_transcript([
            seg(0, 2, "we were working"),
            seg(8, 10, "because we tried"),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])
        result = analyze_editing_intelligence(
            transcript, silence, settings=settings_protection(False), job_id="job1",
        )
        rec = result["recommendations"][0]
        self.assertEqual(rec["classification"], "potentially_removable")
        self.assertFalse(rec["protected"])
        self.assertFalse(result["settings_used"]["protection_enabled"])

    def test_default_protection_enabled(self):
        transcript = make_transcript([
            seg(0, 2, "we were working"),
            seg(8, 10, "because we tried"),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])
        result = analyze_editing_intelligence(transcript, silence, job_id="job1")
        self.assertTrue(result["settings_used"]["protection_enabled"])
        rec = result["recommendations"][0]
        self.assertTrue(rec["protected"])
        self.assertEqual(rec["classification"], "review_worthy")

    def test_no_transcript_safe(self):
        recs = analyze_silence_intervals(
            None, make_silence([{"start": 2.0, "end": 4.0}]), job_id="job1",
        )
        self.assertIsInstance(recs, list)

    def test_deterministic_ids_with_protection(self):
        transcript = make_transcript([
            seg(0, 2, "we were working"),
            seg(8, 10, "because we tried"),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])
        r1 = analyze_silence_intervals(transcript, silence, job_id="job1")
        r2 = analyze_silence_intervals(transcript, silence, job_id="job1")
        self.assertEqual([r.id for r in r1], [r.id for r in r2])


class TestProtectionEDL(unittest.TestCase):
    """Protection and EDL edit-plan eligibility."""

    def _doc(self, recs, source_duration=30.0):
        return build_edl_document(
            job_id="job1", source_video="input.mp4",
            source_duration=source_duration, recommendations=recs,
        )

    def test_protected_review_worthy_not_removal_eligible(self):
        transcript = make_transcript([
            seg(0, 2, "we were working"),
            seg(8, 10, "because we tried"),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])
        recs = analyze_silence_intervals(transcript, silence, job_id="job1")
        doc = self._doc(recs)
        data = edl_document_to_dict(doc)
        valid, error = validate_edl_document(data)
        self.assertTrue(valid, error)
        plan = build_edit_plan(doc)
        self.assertEqual(plan.removal_count, 0)

    def test_unprotected_potentially_removable_still_removal_eligible(self):
        transcript = make_transcript([
            seg(0, 2, "First sentence."),
            seg(8, 10, "Second one."),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])
        recs = analyze_silence_intervals(transcript, silence, job_id="job1")
        doc = self._doc(recs)
        # Accept it so it becomes removal-eligible.
        accepted = Recommendation(**{**recs[0].__dict__, "review_status": "accepted"})
        doc = self._doc([accepted])
        plan = build_edit_plan(doc)
        self.assertEqual(plan.removal_count, 1)

    def test_protected_flag_roundtrips(self):
        transcript = make_transcript([
            seg(0, 2, "we were working"),
            seg(8, 10, "because we tried"),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])
        recs = analyze_silence_intervals(transcript, silence, job_id="job1")
        import tempfile
        doc = self._doc(recs)
        with tempfile.TemporaryDirectory() as d:
            from edl import save_edl, load_edl
            save_edl(doc, d)
            loaded = load_edl(d)
        self.assertTrue(loaded.recommendations[0].protected)

    # --- Regeneration / merge safety (mandatory) ---
    def test_stale_accepted_rec_cannot_bypass_protection_after_regeneration(self):
        transcript = make_transcript([
            seg(0, 2, "we were working"),
            seg(8, 10, "because we tried"),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])

        # 1. Generate with protection disabled -> potentially_removable.
        existing_recs = analyze_silence_intervals(
            transcript, silence, job_id="job1", protection_enabled=False,
        )
        self.assertEqual(existing_recs[0].classification, "potentially_removable")
        self.assertFalse(existing_recs[0].protected)

        # 2. Persist and accept it.
        accepted = Recommendation(**{**existing_recs[0].__dict__, "review_status": "accepted"})
        existing = self._doc([accepted])

        # 3. Regenerate with protection enabled -> review_worthy, protected (new id).
        fresh_recs = analyze_silence_intervals(transcript, silence, job_id="job1")
        self.assertEqual(fresh_recs[0].classification, "review_worthy")
        self.assertTrue(fresh_recs[0].protected)
        self.assertNotEqual(fresh_recs[0].id, existing_recs[0].id)
        fresh = self._doc(fresh_recs)

        # 4. Merge regenerated EDL with previous reviewed EDL.
        merged = merge_edl_documents(existing, fresh)

        # 5. Build the edit plan.
        plan = build_edit_plan(merged)

        # 6. Stale accepted decision cannot bypass protection: nothing removable.
        self.assertEqual(plan.removal_count, 0)
        removable = [
            r for r in merged.recommendations
            if r.review_status in {"accepted", "modified"}
            and r.classification in {"potentially_removable", "long_silence"}
        ]
        self.assertEqual(len(removable), 0)
        self.assertTrue(all(r.protected or r.classification != "potentially_removable"
                            for r in merged.recommendations))


class TestProtectionCoexistence(unittest.TestCase):
    """Protection coexists with Phase 5.1 filler and Phase 5.2 repetition."""

    def test_pause_filler_repetition_spans_do_not_overlap(self):
        transcript = make_transcript([
            seg(0.0, 2.0, "um i i",
                words(("um", 0.0, 0.4), ("i", 0.5, 0.8), ("i", 0.8, 1.1))),
            seg(8.0, 10.0, "done", words(("done", 8.0, 8.6))),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])
        result = analyze_editing_intelligence(transcript, silence, job_id="job1")
        types = {r["type"] for r in result["recommendations"]}
        self.assertIn("pause_analysis", types)
        from filler_detection import FILLER_RECOMMENDATION_TYPE
        from repetition_detection import REPETITION_RECOMMENDATION_TYPE
        self.assertIn(FILLER_RECOMMENDATION_TYPE, types)
        self.assertIn(REPETITION_RECOMMENDATION_TYPE, types)
        spans = sorted((r["start"], r["end"]) for r in result["recommendations"])
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            self.assertLessEqual(e1, s2 + 1e-6)


class TestProtectionRegression(unittest.TestCase):
    """Phase 5.4 must not alter Phase 5.1 / 5.2 / 5.3 behavior."""

    def test_phase53_enrichment_still_works(self):
        rec = analyze_silence_intervals(
            make_transcript([seg(0, 2, "we were working"), seg(4, 6, "report is ready")]),
            make_silence([{"start": 2.0, "end": 4.0}]),
            job_id="job1",
        )[0]
        self.assertEqual(rec.classification, "review_worthy")
        self.assertIn("mid-sentence", rec.risk.lower())

    def test_phase53_classification_confidence_ids_stable_enrichment_on_off(self):
        transcript = make_transcript([
            seg(0, 2, "we were working"),
            seg(4, 6, "report is ready"),
        ])
        silence = make_silence([{"start": 2.0, "end": 4.0}])
        on = analyze_silence_intervals(transcript, silence, job_id="job1")
        off = analyze_silence_intervals(
            transcript, silence, job_id="job1", context_enrichment=False,
        )
        # Protection is applied in both cases, so classification/confidence/ids
        # stay consistent between enrichment on and off.
        self.assertEqual(
            [(r.classification, r.confidence, r.id) for r in on],
            [(r.classification, r.confidence, r.id) for r in off],
        )

    def test_filler_and_repetition_still_conservative(self):
        from filler_detection import detect_filler_recommendations
        from repetition_detection import detect_repetition_recommendations
        transcript = make_transcript([
            seg(0.0, 3.0, "um i i think",
                words(("um", 0.0, 0.4), ("i", 0.5, 0.8), ("i", 0.8, 1.1),
                      ("think", 1.1, 1.5))),
        ])
        self.assertEqual(detect_filler_recommendations(transcript, job_id="job1")[0].classification,
                         "potentially_removable")
        self.assertEqual(detect_repetition_recommendations(transcript, job_id="job1")[0].classification,
                         "potentially_removable")


if __name__ == "__main__":
    unittest.main()
