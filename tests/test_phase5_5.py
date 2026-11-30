"""Tests for Phase 5.5 - Cut-Boundary Refinement.

Synthetic transcript/silence data only: no real media, no pipeline run, no
database or EDL files touched outside of temporary directories. These tests
verify the additive boundary-refinement design:

- original boundaries, durations, and recommendation IDs stay stable;
- refinement is optional, conservative, and evidence-based;
- protected / rejected / ineligible recommendations stay excluded;
- human review decisions and manual boundary edits are never overwritten;
- EDL save/load/merge round-trips with the new additive fields;
- minimum keep-segment duration is evaluated globally in the edit-plan
  compiler without silently altering the plan.

Phase 5.1-5.4 regression behavior is also re-verified here.
"""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from boundary_refinement import (
    BoundaryRefinementSettings,
    RefinementResult,
    apply_boundary_refinement,
    load_boundary_refinement_settings,
    refine_boundaries,
)
from editing_intelligence import (
    Recommendation,
    analyze_editing_intelligence,
    analyze_silence_intervals,
)
from edl import (
    build_edl_document,
    edl_document_to_dict,
    edl_document_from_dict,
    validate_edl_document,
    validate_edl_recommendation,
    merge_edl_documents,
    build_edit_plan,
    save_edl,
    load_edl,
    update_edl_recommendation_status,
    update_edl_recommendation,
)
from filler_detection import detect_filler_recommendations
from repetition_detection import detect_repetition_recommendations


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


def settings_refinement(**overrides):
    cfg = {
        "enabled": True,
        "snap_tolerance": 0.1,
        "boundary_tolerance": 0.25,
        "min_keep_duration": 1.0,
    }
    cfg.update(overrides)
    return {"editing_intelligence": {"boundary_refinement": cfg}}


class TestBoundaryRefinementSettings(unittest.TestCase):
    """Configuration loading and defaults."""

    def test_defaults_are_conservative(self):
        s = BoundaryRefinementSettings()
        self.assertTrue(s.enabled)
        self.assertEqual(s.snap_tolerance, 0.1)
        self.assertEqual(s.boundary_tolerance, 0.25)
        self.assertEqual(s.min_keep_duration, 1.0)

    def test_load_from_settings_dict(self):
        s = load_boundary_refinement_settings(settings_refinement(
            enabled=False, snap_tolerance=0.05, min_keep_duration=2.0,
        ))
        self.assertFalse(s.enabled)
        self.assertEqual(s.snap_tolerance, 0.05)
        self.assertEqual(s.boundary_tolerance, 0.25)
        self.assertEqual(s.min_keep_duration, 2.0)

    def test_missing_settings_use_defaults(self):
        s = load_boundary_refinement_settings(None)
        self.assertTrue(s.enabled)
        s = load_boundary_refinement_settings({})
        self.assertTrue(s.enabled)
        s = load_boundary_refinement_settings({"editing_intelligence": {}})
        self.assertTrue(s.enabled)

    def test_invalid_values_clamped_to_defaults(self):
        s = load_boundary_refinement_settings(settings_refinement(
            snap_tolerance="not-a-number",
            boundary_tolerance=float("nan"),
            min_keep_duration=-5.0,
        ))
        self.assertEqual(s.snap_tolerance, 0.1)
        self.assertEqual(s.boundary_tolerance, 0.25)
        self.assertEqual(s.min_keep_duration, 0.0)

    def test_negative_tolerance_clamped_to_zero(self):
        s = load_boundary_refinement_settings(settings_refinement(
            snap_tolerance=-0.5,
        ))
        self.assertEqual(s.snap_tolerance, 0.0)


class TestRefineBoundariesUnit(unittest.TestCase):
    """refine_boundaries() logic: word snapping, directions, tolerances."""

    SEGS = [
        seg(0.0, 2.0, "First sentence.",
            words(("First", 0.0, 0.8), ("sentence", 0.9, 2.0))),
        seg(8.0, 10.0, "Second one.",
            words(("Second", 8.0, 8.6), ("one", 8.7, 9.0))),
    ]

    def test_start_snaps_to_preceding_word_end(self):
        # Silence starts at 2.1; preceding word "sentence" ends at 2.0
        # (gap 0.1 <= snap_tolerance): start moves earlier to 2.0.
        result = refine_boundaries(2.05, 7.95, self.SEGS,
                                   load_boundary_refinement_settings(settings_refinement(
                                       enabled=True, snap_tolerance=0.1)))
        self.assertTrue(result.refinement_applied)
        self.assertEqual(result.refined_start, 2.0)
        self.assertEqual(result.refined_end, 8.0)  # end gap is 0.05 too -> 8.0

    def test_end_snaps_to_following_word_start(self):
        result = refine_boundaries(2.05, 7.95, self.SEGS,
                                   load_boundary_refinement_settings(settings_refinement(
                                       enabled=True, snap_tolerance=0.1)))
        self.assertEqual(result.refined_end, 8.0)

    def test_both_boundaries_refine_safe_directions(self):
        result = refine_boundaries(2.05, 7.95, self.SEGS,
                                   load_boundary_refinement_settings(settings_refinement(
                                       enabled=True, snap_tolerance=0.1)))
        self.assertTrue(result.refinement_applied)
        self.assertEqual((result.refined_start, result.refined_end), (2.0, 8.0))
        self.assertLess(result.refined_start, 2.05)
        self.assertGreater(result.refined_end, 7.95)

    def test_no_refinement_beyond_tolerance(self):
        # Gap 0.15 > snap_tolerance 0.1: no adjustment.
        result = refine_boundaries(2.1, 7.85, self.SEGS,
                                   load_boundary_refinement_settings(settings_refinement(
                                       enabled=True, snap_tolerance=0.1)))
        self.assertFalse(result.refinement_applied)
        self.assertIsNone(result.refined_start)
        self.assertIsNone(result.refined_end)

    def test_gap_within_tolerance_refines(self):
        # Gap 0.05 <= snap_tolerance 0.1: refines.
        result = refine_boundaries(2.05, 7.95, self.SEGS,
                                   load_boundary_refinement_settings(settings_refinement(
                                       enabled=True, snap_tolerance=0.1)))
        self.assertTrue(result.refinement_applied)
        self.assertEqual((result.refined_start, result.refined_end), (2.0, 8.0))

    def test_disabled_uses_original_boundaries(self):
        result = refine_boundaries(2.1, 7.9, self.SEGS,
                                   BoundaryRefinementSettings(enabled=False))
        self.assertFalse(result.refinement_applied)
        self.assertIsNone(result.refined_start)
        self.assertIsNone(result.refined_end)

    def test_no_transcript_no_refinement(self):
        result = refine_boundaries(2.1, 7.9, None,
                                   load_boundary_refinement_settings(settings_refinement(enabled=True)))
        self.assertFalse(result.refinement_applied)
        self.assertIsNone(result.refined_start)
        self.assertIsNone(result.refined_end)

    def test_empty_segments_no_refinement(self):
        result = refine_boundaries(2.1, 7.9, [],
                                   load_boundary_refinement_settings(settings_refinement(enabled=True)))
        self.assertFalse(result.refinement_applied)

    def test_malformed_word_timestamps_ignored(self):
        segs = [
            seg(0.0, 2.0, "First sentence.",
                words(("First", 0.0, 0.8), ("sentence", "bad", 2.0))),
            seg(8.0, 10.0, "Second one.",
                words(("Second", None, 8.6), ("one", 8.7, 9.0))),
        ]
        # Only fully reliable words count: "sentence" and "Second" dropped.
        # "First" ends 0.8 -> gap 1.3 > 0.1; "one" starts 8.7 -> gap 0.85 > 0.1.
        result = refine_boundaries(2.1, 7.9, segs,
                                   load_boundary_refinement_settings(settings_refinement(
                                       enabled=True, snap_tolerance=0.1)))
        self.assertFalse(result.refinement_applied)
        self.assertIsNone(result.refined_start)
        self.assertIsNone(result.refined_end)

    def test_already_clean_boundaries_not_adjusted(self):
        # Words end/start exactly at the silence boundaries: zero gap, no-op.
        result = refine_boundaries(2.0, 8.0, self.SEGS,
                                   load_boundary_refinement_settings(settings_refinement(
                                       enabled=True, snap_tolerance=0.1)))
        self.assertFalse(result.refinement_applied)
        self.assertIsNone(result.refined_start)
        self.assertIsNone(result.refined_end)

    def test_refinement_never_clips_words(self):
        # A word overlapping the refined interval must reject refinement.
        segs = [
            seg(0.0, 2.0, "First sentence.",
                words(("First", 0.0, 0.8), ("sentence", 0.9, 2.0))),
            seg(2.05, 2.5, "mid speech", words(("mid", 2.05, 2.5))),
            seg(8.0, 10.0, "Second one.",
                words(("Second", 8.0, 8.6), ("one", 8.7, 9.0))),
        ]
        result = refine_boundaries(2.1, 7.9, segs,
                                   load_boundary_refinement_settings(settings_refinement(
                                       enabled=True, snap_tolerance=0.1)))
        self.assertFalse(result.refinement_applied)
        self.assertIsNone(result.refined_start)
        self.assertIsNone(result.refined_end)
        self.assertIn("overlap", result.refinement_reason.lower())
        # Refined bounds expand only into silence gaps between words; no
        # reliable word lies strictly inside the refined interval.
        result = refine_boundaries(2.1, 7.9, self.SEGS,
                                   load_boundary_refinement_settings(settings_refinement(
                                       enabled=True, snap_tolerance=0.1)))
        self.assertTrue(result.refinement_applied)
        for w_start, w_end in [(0.0, 0.8), (0.9, 2.0), (8.0, 8.6), (8.7, 9.0)]:
            self.assertTrue(w_end <= result.refined_start
                            or w_start >= result.refined_end)

    def test_refined_bounds_remain_ordered(self):
        result = refine_boundaries(2.05, 7.95, self.SEGS,
                                   load_boundary_refinement_settings(settings_refinement(
                                       enabled=True, snap_tolerance=0.1)))
        self.assertTrue(result.refinement_applied)
        self.assertLessEqual(result.refined_start, result.refined_end)

    def test_invalid_original_boundaries_skipped(self):
        result = refine_boundaries(7.9, 2.1, self.SEGS,
                                   load_boundary_refinement_settings(settings_refinement(enabled=True)))
        self.assertFalse(result.refinement_applied)
        self.assertIsNone(result.refined_start)
        self.assertIsNone(result.refined_end)

    def test_deterministic(self):
        a = refine_boundaries(2.1, 7.9, self.SEGS,
                              load_boundary_refinement_settings(settings_refinement(enabled=True)))
        b = refine_boundaries(2.1, 7.9, self.SEGS,
                              load_boundary_refinement_settings(settings_refinement(enabled=True)))
        self.assertEqual(a, b)


class TestApplyBoundaryRefinement(unittest.TestCase):
    """Attachment of additive refinement fields to recommendations."""

    SEGS = [
        seg(0.0, 2.0, "First sentence.",
            words(("First", 0.0, 0.8), ("sentence", 0.9, 2.0))),
        seg(8.0, 10.0, "Second one.",
            words(("Second", 8.0, 8.6), ("one", 8.7, 9.0))),
    ]

    def _rec(self, start=2.1, end=7.9, rec_id="rec_x"):
        return Recommendation(
            id=rec_id, type="pause_analysis",
            classification="potentially_removable",
            start=start, end=end, duration=end - start,
            confidence=0.65, reason="Long pause at sentence boundary",
            transcript_context_before="First sentence.",
            transcript_context_after="Second one.",
            risk="Low", uncertainty="None",
        )

    def test_original_fields_unchanged(self):
        rec = self._rec()
        out = apply_boundary_refinement([rec], make_transcript(self.SEGS),
                                        load_boundary_refinement_settings(settings_refinement()))[0]
        self.assertEqual(out.start, 2.1)
        self.assertEqual(out.end, 7.9)
        self.assertAlmostEqual(out.duration, 5.8)
        self.assertEqual(out.id, rec.id)

    def test_refined_fields_added(self):
        rec = self._rec(start=2.05, end=7.95)
        out = apply_boundary_refinement([rec], make_transcript(self.SEGS),
                                        load_boundary_refinement_settings(settings_refinement()))[0]
        self.assertTrue(out.refinement_applied)
        self.assertEqual(out.refined_start, 2.0)
        self.assertEqual(out.refined_end, 8.0)
        self.assertIn("snapped", out.refinement_reason.lower())

    def test_id_stability(self):
        rec = self._rec()
        out = apply_boundary_refinement([rec], make_transcript(self.SEGS),
                                        load_boundary_refinement_settings(settings_refinement()))[0]
        self.assertEqual(out.id, rec.id)
        self.assertEqual(out.start, 2.1)
        self.assertEqual(out.end, 7.9)

    def test_filler_and_repetition_not_refined(self):
        filler = Recommendation(
            id="rec_f", type="filler_word", classification="potentially_removable",
            start=0.5, end=0.9, duration=0.4, confidence=0.9,
            reason="filler", transcript_context_before="",
            transcript_context_after="", risk="Low", uncertainty="None",
        )
        repetition = Recommendation(
            id="rec_r", type="repetition", classification="potentially_removable",
            start=0.5, end=0.9, duration=0.4, confidence=0.85,
            reason="repeat", transcript_context_before="",
            transcript_context_after="", risk="Low", uncertainty="None",
        )
        out = apply_boundary_refinement(
            [filler, repetition], make_transcript(self.SEGS),
            settings_refinement(),
        )
        self.assertFalse(out[0].refinement_applied)
        self.assertFalse(out[1].refinement_applied)
        self.assertIsNone(out[0].refined_start)
        self.assertIsNone(out[1].refined_start)

    def test_no_transcript_safe(self):
        rec = self._rec()
        out = apply_boundary_refinement([rec], None, load_boundary_refinement_settings(settings_refinement()))[0]
        self.assertFalse(out.refinement_applied)
        self.assertIsNone(out.refined_start)

    def test_disabled_keeps_originals(self):
        rec = self._rec()
        out = apply_boundary_refinement([rec], make_transcript(self.SEGS),
                                        load_boundary_refinement_settings(settings_refinement(enabled=False)))[0]
        self.assertFalse(out.refinement_applied)
        self.assertIsNone(out.refined_start)
        self.assertIsNone(out.refined_end)
        self.assertEqual(out.start, 2.1)
        self.assertEqual(out.end, 7.9)


class TestAnalysisIntegration(unittest.TestCase):
    """Refinement through analyze_editing_intelligence."""

    TRANSCRIPT = make_transcript([
        seg(0.0, 2.0, "First sentence.",
            words(("First", 0.0, 0.8), ("sentence", 0.9, 2.0))),
        seg(8.0, 10.0, "Second one.",
            words(("Second", 8.0, 8.6), ("one", 8.7, 9.0))),
    ])
    SILENCE = make_silence([{"start": 2.05, "end": 7.95}])

    def test_end_to_end_refinement(self):
        result = analyze_editing_intelligence(
            self.TRANSCRIPT, self.SILENCE, job_id="job1",
            settings=settings_refinement(),
        )
        rec = result["recommendations"][0]
        self.assertEqual(rec["start"], 2.05)
        self.assertEqual(rec["end"], 7.95)
        self.assertAlmostEqual(rec["duration"], 5.9)
        self.assertTrue(rec["refinement_applied"])
        self.assertEqual(rec["refined_start"], 2.0)
        self.assertEqual(rec["refined_end"], 8.0)

    def test_sentence_boundary_corroboration_in_reason(self):
        result = analyze_editing_intelligence(
            self.TRANSCRIPT, self.SILENCE, job_id="job1",
            settings=settings_refinement(),
        )
        rec = result["recommendations"][0]
        self.assertIn("sentence boundary", rec["refinement_reason"].lower())

    def test_disabled_no_refinement_in_analysis(self):
        result = analyze_editing_intelligence(
            self.TRANSCRIPT, self.SILENCE, job_id="job1",
            settings=settings_refinement(enabled=False),
        )
        rec = result["recommendations"][0]
        self.assertFalse(rec["refinement_applied"])
        self.assertIsNone(rec["refined_start"])
        self.assertFalse(result["settings_used"]["boundary_refinement"]["enabled"])

    def test_default_settings_used_reports_refinement(self):
        result = analyze_editing_intelligence(
            self.TRANSCRIPT, self.SILENCE, job_id="job1",
        )
        self.assertIn("boundary_refinement", result["settings_used"])
        self.assertTrue(result["settings_used"]["boundary_refinement"]["enabled"])

    def test_no_transcript_safe(self):
        result = analyze_editing_intelligence(
            None, self.SILENCE, job_id="job1",
            settings=settings_refinement(),
        )
        self.assertIsInstance(result["recommendations"], list)

    def test_malformed_word_timestamps_no_refinement(self):
        transcript = make_transcript([
            seg(0.0, 2.0, "First sentence.",
                words(("First", 0.0, 0.8), ("sentence", "bad", 2.0))),
            seg(8.0, 10.0, "Second one.",
                words(("Second", None, 8.6), ("one", 8.7, 9.0))),
        ])
        result = analyze_editing_intelligence(
            transcript, self.SILENCE, job_id="job1",
            settings=settings_refinement(),
        )
        rec = result["recommendations"][0]
        self.assertFalse(rec["refinement_applied"])
        self.assertEqual(rec["start"], 2.05)
        self.assertEqual(rec["end"], 7.95)


class TestProtectionCompatibility(unittest.TestCase):
    """Phase 5.4 protection must remain intact with refinement."""

    def _doc(self, recs, source_duration=30.0):
        return build_edl_document(
            job_id="job1", source_video="input.mp4",
            source_duration=source_duration, recommendations=recs,
        )

    def test_protected_rec_excluded_from_plan_when_refined(self):
        # Long pause before "because": protected -> downgraded to
        # review_worthy; even refined, it must never be removal-eligible.
        transcript = make_transcript([
            seg(0.0, 2.0, "we were working",
                words(("we", 0.0, 0.4), ("were", 0.5, 0.9),
                      ("working", 1.0, 2.0))),
            seg(8.0, 10.0, "because we tried",
                words(("because", 8.0, 8.6), ("we", 8.7, 9.0),
                      ("tried", 9.1, 10.0))),
        ])
        silence = make_silence([{"start": 2.1, "end": 7.9}])
        result = analyze_editing_intelligence(
            transcript, silence, job_id="job1", settings=settings_refinement(),
        )
        recs = result["recommendations"]
        pause = recs[0]
        self.assertTrue(pause["protected"])
        self.assertEqual(pause["classification"], "review_worthy")
        # Refinement fields may be present but must not unlock removal.
        doc = self._doc([Recommendation(**r) for r in recs])
        plan = build_edit_plan(doc)
        self.assertEqual(plan.removal_count, 0)

    def test_refinement_never_auto_accepts(self):
        transcript = make_transcript([
            seg(0.0, 2.0, "First sentence."),
            seg(8.0, 10.0, "Second one."),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])
        result = analyze_editing_intelligence(
            transcript, silence, job_id="job1", settings=settings_refinement(),
        )
        for rec in result["recommendations"]:
            self.assertEqual(rec["review_status"], "pending")

    def test_rejected_excluded_even_when_refined(self):
        transcript = make_transcript([
            seg(0.0, 2.0, "First sentence.", words(("First", 0.0, 0.8),
                                                    ("sentence", 0.9, 2.0))),
            seg(8.0, 10.0, "Second one.", words(("Second", 8.0, 8.6),
                                                  ("one", 8.7, 9.0))),
        ])
        silence = make_silence([{"start": 2.1, "end": 7.9}])
        result = analyze_editing_intelligence(
            transcript, silence, job_id="job1", settings=settings_refinement(),
        )
        rec = result["recommendations"][0]
        rejected = Recommendation(**{**rec, "review_status": "rejected"})
        doc = self._doc([rejected])
        plan = build_edit_plan(doc)
        self.assertEqual(plan.removal_count, 0)

    def test_accepted_uses_refined_bounds(self):
        transcript = make_transcript([
            seg(0.0, 2.0, "First sentence.", words(("First", 0.0, 0.8),
                                                    ("sentence", 0.9, 2.0))),
            seg(8.0, 10.0, "Second one.", words(("Second", 8.0, 8.6),
                                                  ("one", 8.7, 9.0))),
        ])
        silence = make_silence([{"start": 2.05, "end": 7.95}])
        result = analyze_editing_intelligence(
            transcript, silence, job_id="job1", settings=settings_refinement(),
        )
        rec = result["recommendations"][0]
        self.assertTrue(rec["refinement_applied"])
        accepted = Recommendation(**{**rec, "review_status": "accepted"})
        doc = self._doc([accepted])
        plan = build_edit_plan(doc)
        self.assertEqual(plan.removal_count, 1)
        self.assertEqual((plan.removals[0].start, plan.removals[0].end),
                         (2.0, 8.0))

    def test_modified_retains_review_decision(self):
        transcript = make_transcript([
        seg(0.0, 2.0, "First sentence."),
        seg(8.0, 10.0, "Second one."),
        ])
        silence = make_silence([{"start": 2.0, "end": 8.0}])
        result = analyze_editing_intelligence(
            transcript, silence, job_id="job1", settings=settings_refinement(),
        )
        rec = result["recommendations"][0]
        modified = Recommendation(**{**rec, "review_status": "modified"})
        self.assertEqual(modified.review_status, "modified")
        self.assertEqual(modified.id, rec["id"])

    def test_manual_boundary_edit_clears_refinement(self):
        with tempfile.TemporaryDirectory() as d:
            transcript = make_transcript([
                seg(0.0, 2.0, "First sentence.", words(("First", 0.0, 0.8),
                                                        ("sentence", 0.9, 2.0))),
                seg(8.0, 10.0, "Second one.", words(("Second", 8.0, 8.6),
                                                      ("one", 8.7, 9.0))),
            ])
            silence = make_silence([{"start": 2.05, "end": 7.95}])
            result = analyze_editing_intelligence(
                transcript, silence, job_id="job1", settings=settings_refinement(),
            )
            rec = result["recommendations"][0]
            self.assertTrue(rec["refinement_applied"])
            self.assertEqual(rec["refined_start"], 2.0)
            self.assertEqual(rec["refined_end"], 8.0)
            doc = build_edl_document(
                job_id="job1", source_video="input.mp4",
                source_duration=30.0,
                recommendations=[Recommendation(**rec)],
            )
            save_edl(doc, d)
            # Human edits the boundary manually.
            updated = update_edl_recommendation(
                d, rec["id"], {"end": 7.5},
            )
            saved = updated.recommendations[0]
            self.assertEqual(saved.end, 7.5)
            self.assertFalse(saved.refinement_applied)
            self.assertIsNone(saved.refined_start)
            self.assertIsNone(saved.refined_end)
            self.assertEqual(saved.review_status, "modified")
            # Plan uses the manual boundary, not the refined one.
            plan = build_edit_plan(updated)
            self.assertEqual((plan.removals[0].start, plan.removals[0].end),
                             (2.05, 7.5))

    def test_protected_flags_roundtrip_with_refinement(self):
        transcript = make_transcript([
            seg(0.0, 2.0, "we were working",
                words(("we", 0.0, 0.4), ("were", 0.5, 0.9),
                      ("working", 1.0, 2.0))),
            seg(8.0, 10.0, "because we tried",
                words(("because", 8.0, 8.6), ("we", 8.7, 9.0),
                      ("tried", 9.1, 10.0))),
        ])
        silence = make_silence([{"start": 2.1, "end": 7.9}])
        result = analyze_editing_intelligence(
            transcript, silence, job_id="job1", settings=settings_refinement(),
        )
        doc = self._doc([Recommendation(**r) for r in result["recommendations"]])
        with tempfile.TemporaryDirectory() as d:
            save_edl(doc, d)
            loaded = load_edl(d)
        self.assertTrue(loaded.recommendations[0].protected)


class TestMinKeepDuration(unittest.TestCase):
    """Minimum keep-segment duration evaluated globally in the compiler."""

    def _doc(self, recs, source_duration=100.0):
        return build_edl_document(
            job_id="job1", source_video="input.mp4",
            source_duration=source_duration, recommendations=recs,
        )

    def _rec(self, rid, start, end, status="accepted",
             classification="potentially_removable"):
        return make_sample_rec(rid, classification, start, end, status)

    def test_tiny_keep_segment_reported_plan_unchanged(self):
        recs = [
            self._rec("r1", 10.0, 20.0),
            self._rec("r2", 50.0, 60.0),
        ]
        doc = self._doc(recs)
        plan = build_edit_plan(doc, min_keep_duration=15.0)
        self.assertEqual(plan.removal_count, 2)
        self.assertEqual(len(plan.keeps), 3)
        # Keeps: [0,10] (10s < 15s -> violation), [20,50], [60,100].
        violations = plan.keep_violations
        self.assertTrue(any(v["start"] == 0.0 and v["end"] == 10.0
                            for v in violations))
        # Plan preserved: nothing silently removed or merged.
        self.assertEqual((plan.removals[0].start, plan.removals[0].end),
                         (10.0, 20.0))
        self.assertEqual((plan.removals[1].start, plan.removals[1].end),
                         (50.0, 60.0))

    def test_no_violations_when_threshold_zero(self):
        recs = [self._rec("r1", 10.0, 20.0)]
        doc = self._doc(recs)
        plan = build_edit_plan(doc, min_keep_duration=0.0)
        self.assertEqual(plan.keep_violations, [])
        self.assertEqual(plan.removal_count, 1)

    def test_adjacent_removals_merged_before_keep_eval(self):
        recs = [
            self._rec("r1", 10.0, 20.0),
            self._rec("r2", 20.0, 30.0),
        ]
        doc = self._doc(recs)
        plan = build_edit_plan(doc, min_keep_duration=5.0)
        self.assertEqual(plan.removal_count, 1)
        self.assertEqual((plan.removals[0].start, plan.removals[0].end),
                         (10.0, 30.0))
        self.assertEqual(plan.keep_violations, [])

    def test_overlapping_removals_merged_before_keep_eval(self):
        recs = [
            self._rec("r1", 10.0, 25.0),
            self._rec("r2", 20.0, 35.0),
        ]
        doc = self._doc(recs)
        plan = build_edit_plan(doc, min_keep_duration=5.0)
        self.assertEqual(plan.removal_count, 1)
        self.assertEqual((plan.removals[0].start, plan.removals[0].end),
                         (10.0, 35.0))

    def test_tiny_trailing_keep_segment_reported(self):
        recs = [self._rec("r1", 0.0, 98.0)]
        doc = self._doc(recs, source_duration=100.0)
        plan = build_edit_plan(doc, min_keep_duration=5.0)
        self.assertEqual(plan.removal_count, 1)
        violations = [v for v in plan.keep_violations]
        self.assertTrue(any(v["start"] == 98.0 and v["end"] == 100.0
                            for v in violations))

    def test_min_keep_default_no_op(self):
        recs = [self._rec("r1", 10.0, 20.0)]
        doc = self._doc(recs)
        plan = build_edit_plan(doc)
        self.assertEqual(plan.min_keep_duration, 0.0)
        self.assertEqual(plan.keep_violations, [])

    def test_refined_bounds_and_min_keep_together(self):
        transcript = make_transcript([
            seg(0.0, 2.0, "First sentence.", words(("First", 0.0, 0.8),
                                                    ("sentence", 0.9, 2.0))),
            seg(8.0, 10.0, "Second one.", words(("Second", 8.0, 8.6),
                                                  ("one", 8.7, 9.0))),
            seg(15.0, 17.0, "Third sentence."),
            seg(23.0, 25.0, "Fourth one."),
        ])
        silence = make_silence([
            {"start": 2.05, "end": 7.95},
            {"start": 17.1, "end": 22.9},
        ])
        result = analyze_editing_intelligence(
            transcript, silence, job_id="job1", settings=settings_refinement(),
        )
        # Accept both removal candidates (analysis outputs them pending).
        recs = [Recommendation(**{**r, "review_status": "accepted"})
                for r in result["recommendations"]
                if r["type"] == "pause_analysis"]
        doc = self._doc(recs, source_duration=30.0)
        plan = build_edit_plan(doc, min_keep_duration=5.0)
        self.assertEqual(plan.removal_count, 2)
        # First removal uses refined bounds [2.0, 8.0]; second [17.1, 22.9]
        # has no word timestamps so it is not refined. Keep [0.0, 2.0] is
        # 2s < 5s -> violation; [8.0, 17.1] and [22.9, 30.0] are fine.
        self.assertTrue(any(v["start"] == 0.0 and v["end"] == 2.0
                            for v in plan.keep_violations))


def make_sample_rec(rid, classification, start, end, status):
    return Recommendation(
        id=rid, type="pause_analysis", classification=classification,
        start=start, end=end, duration=end - start, confidence=0.8,
        reason="test", transcript_context_before="", transcript_context_after="",
        risk="low", uncertainty="none", review_status=status,
    )


class TestEDLIntegration(unittest.TestCase):
    """EDL structures and serialization with additive refinement fields."""

    def test_old_document_without_refined_fields_loads(self):
        data = {
            "schema_version": "1.0",
            "job_id": "job1",
            "source_video": "input.mp4",
            "source_duration": 30.0,
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "recommendations": [
                {
                    "id": "rec_1", "type": "pause_analysis",
                    "classification": "potentially_removable",
                    "start": 2.0, "end": 5.0, "duration": 3.0,
                    "confidence": 0.8, "reason": "r",
                    "transcript_context_before": "b",
                    "transcript_context_after": "a",
                    "risk": "low", "uncertainty": "u",
                    "review_status": "accepted",
                },
            ],
            "summary": {
                "total_recommendations": 1,
                "by_classification": {"potentially_removable": 1},
                "by_review_status": {"accepted": 1},
                "total_proposed_duration": 3.0,
                "total_potentially_removable_duration": 3.0,
            },
        }
        valid, error = validate_edl_document(data)
        self.assertTrue(valid, error)
        doc = edl_document_from_dict(data)
        self.assertIsNone(doc.recommendations[0].refined_start)
        self.assertFalse(doc.recommendations[0].refinement_applied)
        self.assertEqual(doc.recommendations[0].refinement_reason, "")

    def test_refinement_fields_round_trip_dict(self):
        rec = Recommendation(
            id="rec_1", type="pause_analysis",
            classification="potentially_removable", start=2.1, end=7.9,
            duration=5.8, confidence=0.65, reason="r",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="u", review_status="accepted",
            refined_start=2.0, refined_end=8.0,
            refinement_applied=True, refinement_reason="snapped to words",
        )
        doc = build_edl_document(
            job_id="job1", source_video="input.mp4",
            source_duration=30.0, recommendations=[rec],
        )
        data = edl_document_to_dict(doc)
        self.assertEqual(data["recommendations"][0]["refined_start"], 2.0)
        self.assertEqual(data["recommendations"][0]["refined_end"], 8.0)
        self.assertTrue(data["recommendations"][0]["refinement_applied"])
        loaded = edl_document_from_dict(data)
        r = loaded.recommendations[0]
        self.assertEqual(r.refined_start, 2.0)
        self.assertEqual(r.refined_end, 8.0)
        self.assertTrue(r.refinement_applied)
        self.assertEqual(r.refinement_reason, "snapped to words")
        self.assertEqual(r.id, "rec_1")

    def test_save_load_roundtrip_preserves_refinement(self):
        rec = Recommendation(
            id="rec_1", type="pause_analysis",
            classification="potentially_removable", start=2.1, end=7.9,
            duration=5.8, confidence=0.65, reason="r",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="u", review_status="pending",
            refined_start=2.0, refined_end=8.0,
            refinement_applied=True, refinement_reason="snapped",
        )
        doc = build_edl_document(
            job_id="job1", source_video="input.mp4",
            source_duration=30.0, recommendations=[rec],
        )
        with tempfile.TemporaryDirectory() as d:
            save_edl(doc, d)
            loaded = load_edl(d)
        r = loaded.recommendations[0]
        self.assertEqual(r.refined_start, 2.0)
        self.assertEqual(r.refined_end, 8.0)
        self.assertTrue(r.refinement_applied)
        self.assertEqual(r.refinement_reason, "snapped")

    def test_validation_rejects_inverted_refined_bounds(self):
        rec = Recommendation(
            id="rec_1", type="pause_analysis",
            classification="potentially_removable", start=2.0, end=5.0,
            duration=3.0, confidence=0.8, reason="r",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="u",
            refined_start=4.0, refined_end=3.0,
            refinement_applied=True, refinement_reason="bad",
        )
        doc = build_edl_document(
            job_id="job1", source_video="input.mp4",
            source_duration=30.0, recommendations=[rec],
        )
        data = edl_document_to_dict(doc)
        valid, error = validate_edl_document(data)
        self.assertFalse(valid)
        self.assertIn("refined", error.lower())
        with self.assertRaises(ValueError):
            edl_document_from_dict(data)

    def test_validation_accepts_null_refined_bounds(self):
        rec = Recommendation(
            id="rec_1", type="pause_analysis",
            classification="potentially_removable", start=2.0, end=5.0,
            duration=3.0, confidence=0.8, reason="r",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="u",
            refined_start=None, refined_end=None,
            refinement_applied=False, refinement_reason="",
        )
        doc = build_edl_document(
            job_id="job1", source_video="input.mp4",
            source_duration=30.0, recommendations=[rec],
        )
        data = edl_document_to_dict(doc)
        valid, error = validate_edl_document(data)
        self.assertTrue(valid, error)

    def test_merge_preserves_review_decisions_and_refinement(self):
        old_rec = Recommendation(
            id="rec_1", type="pause_analysis",
            classification="potentially_removable", start=2.1, end=7.9,
            duration=5.8, confidence=0.65, reason="human decision",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="u", review_status="accepted",
            refined_start=2.0, refined_end=8.0,
            refinement_applied=True, refinement_reason="snapped",
        )
        new_rec = Recommendation(
            id="rec_1", type="pause_analysis",
            classification="potentially_removable", start=2.1, end=7.9,
            duration=5.8, confidence=0.65, reason="fresh ai",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="u", review_status="pending",
        )
        old_doc = build_edl_document(
            job_id="job1", source_video="input.mp4",
            source_duration=30.0, recommendations=[old_rec],
        )
        new_doc = build_edl_document(
            job_id="job1", source_video="input.mp4",
            source_duration=30.0, recommendations=[new_rec],
        )
        merged = merge_edl_documents(old_doc, new_doc)
        r = merged.recommendations[0]
        self.assertEqual(r.review_status, "accepted")
        self.assertEqual(r.reason, "human decision")
        # Refinement fields carried on the preserved reviewed recommendation.
        self.assertEqual(r.refined_start, 2.0)
        self.assertEqual(r.refined_end, 8.0)

    def test_edit_plan_uses_refined_bounds_when_applicable(self):
        rec = Recommendation(
            id="rec_1", type="pause_analysis",
            classification="potentially_removable", start=2.1, end=7.9,
            duration=5.8, confidence=0.65, reason="r",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="u", review_status="accepted",
            refined_start=2.0, refined_end=8.0,
            refinement_applied=True, refinement_reason="snapped",
        )
        doc = build_edl_document(
            job_id="job1", source_video="input.mp4",
            source_duration=30.0, recommendations=[rec],
        )
        plan = build_edit_plan(doc)
        self.assertEqual(plan.removal_count, 1)
        self.assertEqual((plan.removals[0].start, plan.removals[0].end),
                         (2.0, 8.0))

    def test_edit_plan_falls_back_to_original_when_refined_invalid(self):
        rec = Recommendation(
            id="rec_1", type="pause_analysis",
            classification="potentially_removable", start=2.1, end=7.9,
            duration=5.8, confidence=0.65, reason="r",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="u", review_status="accepted",
            refined_start=9.0, refined_end=8.0,  # inverted: invalid
            refinement_applied=True, refinement_reason="bad",
        )
        doc = build_edl_document(
            job_id="job1", source_video="input.mp4",
            source_duration=30.0, recommendations=[rec],
        )
        plan = build_edit_plan(doc)
        self.assertEqual(plan.removal_count, 1)
        self.assertEqual((plan.removals[0].start, plan.removals[0].end),
                         (2.1, 7.9))

    def test_edit_plan_excludes_protected_rejected_ineligible_with_refinement(self):
        protected = Recommendation(
            id="p1", type="pause_analysis",
            classification="review_worthy", start=2.1, end=7.9, duration=5.8,
            confidence=0.5, reason="r", transcript_context_before="b",
            transcript_context_after="a", risk="low", uncertainty="u",
            review_status="accepted", protected=True,
            refined_start=2.0, refined_end=8.0, refinement_applied=True,
            refinement_reason="snapped",
        )
        rejected = Recommendation(
            id="r1", type="pause_analysis",
            classification="potentially_removable", start=10.0, end=12.0,
            duration=2.0, confidence=0.8, reason="r",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="u", review_status="rejected",
            refined_start=10.0, refined_end=12.0, refinement_applied=True,
            refinement_reason="snapped",
        )
        pending = Recommendation(
            id="p2", type="pause_analysis",
            classification="potentially_removable", start=20.0, end=25.0,
            duration=5.0, confidence=0.8, reason="r",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="u", review_status="pending",
            refined_start=20.0, refined_end=25.0, refinement_applied=True,
            refinement_reason="snapped",
        )
        natural = Recommendation(
            id="n1", type="pause_analysis",
            classification="natural_pause", start=30.0, end=35.0, duration=5.0,
            confidence=0.9, reason="r", transcript_context_before="b",
            transcript_context_after="a", risk="low", uncertainty="u",
            review_status="accepted",
            refined_start=30.0, refined_end=35.0, refinement_applied=True,
            refinement_reason="snapped",
        )
        doc = build_edl_document(
            job_id="job1", source_video="input.mp4",
            source_duration=100.0,
            recommendations=[protected, rejected, pending, natural],
        )
        plan = build_edit_plan(doc)
        self.assertEqual(plan.removal_count, 0)


class TestRegressionPhases51to54(unittest.TestCase):
    """Phase 5.5 must not alter Phase 5.1-5.4 behavior."""

    TRANSCRIPT = make_transcript([
        seg(0.0, 2.0, "we were working",
            words(("we", 0.0, 0.4), ("were", 0.5, 0.9),
                  ("working", 1.0, 2.0))),
        seg(8.0, 10.0, "because we tried",
            words(("because", 8.0, 8.6), ("we", 8.7, 9.0),
                  ("tried", 9.1, 10.0))),
    ])
    SILENCE = make_silence([{"start": 2.0, "end": 8.0}])

    def test_protection_downgrade_still_works(self):
        result = analyze_editing_intelligence(
            self.TRANSCRIPT, self.SILENCE, job_id="job1",
            settings=settings_refinement(),
        )
        rec = result["recommendations"][0]
        self.assertEqual(rec["classification"], "review_worthy")
        self.assertTrue(rec["protected"])
        self.assertIn("because", rec["reason"].lower())

    def test_protection_disabled_still_removable(self):
        result = analyze_editing_intelligence(
            self.TRANSCRIPT, self.SILENCE, job_id="job1",
            settings={"editing_intelligence": {"protection": {"enabled": False}}},
        )
        rec = result["recommendations"][0]
        self.assertEqual(rec["classification"], "potentially_removable")
        self.assertFalse(rec["protected"])

    def test_ids_stable_with_and_without_refinement(self):
        on = analyze_editing_intelligence(
            self.TRANSCRIPT, self.SILENCE, job_id="job1",
            settings=settings_refinement(),
        )
        off = analyze_editing_intelligence(
            self.TRANSCRIPT, self.SILENCE, job_id="job1",
            settings=settings_refinement(enabled=False),
        )
        self.assertEqual(
            [r["id"] for r in on["recommendations"]],
            [r["id"] for r in off["recommendations"]],
        )

    def test_ids_deterministic_across_runs(self):
        a = analyze_editing_intelligence(
            self.TRANSCRIPT, self.SILENCE, job_id="job1",
            settings=settings_refinement(),
        )
        b = analyze_editing_intelligence(
            self.TRANSCRIPT, self.SILENCE, job_id="job1",
            settings=settings_refinement(),
        )
        self.assertEqual([r["id"] for r in a["recommendations"]],
                         [r["id"] for r in b["recommendations"]])

    def test_filler_still_conservative(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "um i i think",
                words(("um", 0.0, 0.4), ("i", 0.5, 0.8), ("i", 0.8, 1.1),
                      ("think", 1.1, 1.5))),
        ])
        self.assertEqual(detect_filler_recommendations(transcript, job_id="job1")[0].classification,
                         "potentially_removable")

    def test_repetition_still_conservative(self):
        transcript = make_transcript([
            seg(0.0, 3.0, "i i think",
                words(("i", 0.0, 0.4), ("i", 0.5, 0.8), ("think", 1.1, 1.5))),
        ])
        self.assertEqual(detect_repetition_recommendations(transcript, job_id="job1")[0].classification,
                         "potentially_removable")


if __name__ == "__main__":
    unittest.main()
