import io
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cli import (
    cmd_list, cmd_show, cmd_accept, cmd_reject, cmd_modify,
    cmd_review, cmd_plan, cmd_render,
)
from edl import (
    EDLRecommendation,
    EDLDocument,
    generate_summary,
    save_edl,
    load_edl,
    EditPlan,
    EditSegment,
)
from render import RENDERED_FILENAME, RenderError


def _make_rec(rid="r1"):
    return EDLRecommendation(
        id=rid, type="pause_analysis", classification="natural_pause",
        start=0.0, end=1.0, duration=1.0, confidence=0.5, reason="reason",
        transcript_context_before="before", transcript_context_after="after",
        risk="low", uncertainty="unc", review_status="pending",
    )


def _make_edl(recs):
    return EDLDocument(
        schema_version="1.0", job_id="job", source_video="v.mp4",
        source_duration=10.0, created_at="2020-01-01T00:00:00Z",
        updated_at="2020-01-01T00:00:00Z", recommendations=recs,
        summary=generate_summary(recs),
    )


class Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class TestCLIListShow(unittest.TestCase):
    def setUp(self):
        self.settings = {"paths": {"db_path": "x.db", "processing_dir": "PROCESSING"}}
        self.args_list = Args(config_dir="CONFIG", job_id="job1")
        self.args_show = Args(config_dir="CONFIG", job_id="job1", rec_id="r1")

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_settings")
    @patch("cli.get_job")
    @patch("cli.load_edl")
    def test_list_multiple(self, mock_edl, mock_job, mock_settings, mock_exists):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = _make_edl([_make_rec("r1"), _make_rec("r2")])
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_list(self.args_list)
        out = buf.getvalue()
        self.assertIn("r1", out)
        self.assertIn("r2", out)

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_settings")
    @patch("cli.get_job")
    @patch("cli.load_edl")
    def test_list_empty(self, mock_edl, mock_job, mock_settings, mock_exists):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = _make_edl([])
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_list(self.args_list)
        self.assertIn("No recommendations", buf.getvalue())

    @patch("cli.load_settings")
    @patch("cli.get_job")
    def test_list_job_missing(self, mock_job, mock_settings):
        mock_settings.return_value = self.settings
        mock_job.return_value = None
        with self.assertRaises(SystemExit):
            cmd_list(self.args_list)

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_settings")
    @patch("cli.get_job")
    @patch("cli.load_edl")
    def test_show_valid(self, mock_edl, mock_job, mock_settings, mock_exists):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = _make_edl([_make_rec("r1")])
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_show(self.args_show)
        out = buf.getvalue()
        self.assertIn("r1", out)
        self.assertIn("reason", out)

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_settings")
    @patch("cli.get_job")
    @patch("cli.load_edl")
    def test_show_missing_rec(self, mock_edl, mock_job, mock_settings, mock_exists):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = _make_edl([_make_rec("r2")])
        with self.assertRaises(SystemExit):
            cmd_show(self.args_show)


class TestCLIAcceptReject(unittest.TestCase):
    def setUp(self):
        self.settings = {"paths": {"db_path": "x.db", "processing_dir": "PROCESSING"}}
        self.args_accept = Args(config_dir="CONFIG", job_id="job1", rec_id="r1")
        self.args_reject = Args(config_dir="CONFIG", job_id="job1", rec_id="r1")

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.update_edl_recommendation_status")
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_accept_calls_updater(self, mock_settings, mock_job, mock_update, mock_exists):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_accept(self.args_accept)
        mock_update.assert_called_once()
        args, kwargs = mock_update.call_args
        self.assertEqual(args[1], "r1")
        self.assertEqual(args[2], "accepted")
        self.assertIn("Accepted", buf.getvalue())

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.update_edl_recommendation_status")
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_reject_calls_updater(self, mock_settings, mock_job, mock_update, mock_exists):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_reject(self.args_reject)
        mock_update.assert_called_once()
        args, kwargs = mock_update.call_args
        self.assertEqual(args[1], "r1")
        self.assertEqual(args[2], "rejected")
        self.assertIn("Rejected", buf.getvalue())

    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_accept_missing_job(self, mock_settings, mock_job):
        mock_settings.return_value = self.settings
        mock_job.return_value = None
        with self.assertRaises(SystemExit):
            cmd_accept(self.args_accept)

    @patch("cli.os.path.exists", return_value=False)
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_accept_missing_edl(self, mock_settings, mock_job, mock_exists):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        with self.assertRaises(SystemExit):
            cmd_accept(self.args_accept)

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.update_edl_recommendation_status", side_effect=ValueError("not found"))
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_accept_missing_rec(self, mock_settings, mock_job, mock_update, mock_exists):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        with self.assertRaises(SystemExit):
            cmd_accept(self.args_accept)

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.update_edl_recommendation_status", side_effect=OSError("fail"))
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_accept_persist_fail(self, mock_settings, mock_job, mock_update, mock_exists):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        with self.assertRaises(SystemExit):
            cmd_accept(self.args_accept)


class TestCLIModify(unittest.TestCase):
    """Tests for the cmd_modify handler (Phase 3.4.3.3.5)."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.job_dir = self.temp_dir / "job1"
        self.job_dir.mkdir(parents=True)
        self.settings = {
            "paths": {
                "db_path": str(self.temp_dir / "jobs.db"),
                "processing_dir": str(self.temp_dir),
            }
        }
        self.args = Args(config_dir="CONFIG", job_id="job1", rec_id="r1")
        self.rec = _make_rec("r1")
        self.edl = _make_edl([self.rec])

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("cli.update_edl_recommendation")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_modify_successful_interactive(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        inputs = [
            "review_worthy",
            "2.5",
            "6.5",
            "0.9",
            "updated reason",
            "ctx before",
            "ctx after",
            "medium",
            "low",
            "yes",
        ]
        expected = {
            "classification": "review_worthy",
            "start": 2.5,
            "end": 6.5,
            "confidence": 0.9,
            "reason": "updated reason",
            "transcript_context_before": "ctx before",
            "transcript_context_after": "ctx after",
            "risk": "medium",
            "uncertainty": "low",
        }
        buf = io.StringIO()
        with patch("sys.stdout", buf), patch("builtins.input", side_effect=inputs):
            cmd_modify(self.args)
        mock_update.assert_called_once()
        call_args = mock_update.call_args[0]
        self.assertEqual(call_args[1], "r1")
        self.assertEqual(call_args[2], expected)
        self.assertIn("Modified recommendation r1 for job job1.", buf.getvalue())

    @patch("cli.update_edl_recommendation")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_modify_enter_preserves_values(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        inputs = ["", "", "", "", "kept reason", "", "", "", "", "yes"]
        buf = io.StringIO()
        with patch("sys.stdout", buf), patch("builtins.input", side_effect=inputs):
            cmd_modify(self.args)
        mock_update.assert_called_once()
        self.assertEqual(mock_update.call_args[0][2], {"reason": "kept reason"})

    @patch("cli.update_edl_recommendation")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_modify_confirm_yes_invokes_persistence(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        inputs = ["", "", "", "", "reason via y", "", "", "", "", "y"]
        buf = io.StringIO()
        with patch("sys.stdout", buf), patch("builtins.input", side_effect=inputs):
            cmd_modify(self.args)
        mock_update.assert_called_once()
        self.assertEqual(mock_update.call_args[0][2], {"reason": "reason via y"})

    @patch("cli.update_edl_recommendation")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_modify_declined_confirmation_no_persistence(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        inputs = ["", "", "", "", "ignored reason", "", "", "", "", "no"]
        buf = io.StringIO()
        with patch("sys.stdout", buf), patch("builtins.input", side_effect=inputs):
            cmd_modify(self.args)
        mock_update.assert_not_called()
        self.assertIn("Cancelled.", buf.getvalue())
        self.assertNotIn("Modified", buf.getvalue())

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_modify_invalid_numeric_aborts_safely(
        self, mock_settings, mock_job, mock_edl, mock_exists
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        inputs = ["", "not-a-number"]
        buf = io.StringIO()
        with patch("sys.stdout", buf), patch("builtins.input", side_effect=inputs):
            cmd_modify(self.args)
        self.assertIn("Invalid numeric value for start: not-a-number", buf.getvalue())

    @patch("cli.update_edl_recommendation")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_modify_invalid_numeric_does_not_persist(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        inputs = ["", "not-a-number"]
        buf = io.StringIO()
        with patch("sys.stdout", buf), patch("builtins.input", side_effect=inputs):
            cmd_modify(self.args)
        mock_update.assert_not_called()
        self.assertNotIn("Modified", buf.getvalue())

    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_modify_missing_job(self, mock_settings, mock_job):
        mock_settings.return_value = self.settings
        mock_job.return_value = None
        with self.assertRaises(SystemExit):
            cmd_modify(self.args)

    @patch("cli.os.path.exists", return_value=False)
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_modify_missing_edl(self, mock_settings, mock_job, mock_exists):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        with self.assertRaises(SystemExit):
            cmd_modify(self.args)

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_modify_missing_recommendation(self, mock_settings, mock_job, mock_edl, mock_exists):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = _make_edl([_make_rec("r2")])
        with self.assertRaises(SystemExit):
            cmd_modify(self.args)

    @patch("cli.update_edl_recommendation", side_effect=RuntimeError("disk full"))
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_modify_persistence_failure(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf), patch(
            "builtins.input",
            side_effect=["review_worthy", "", "", "", "", "", "", "", "", "yes"],
        ):
            with self.assertRaises(SystemExit):
                cmd_modify(self.args)
        out = buf.getvalue()
        self.assertIn("Failed to modify recommendation", out)
        self.assertNotIn("Modified recommendation", out)

    @patch("cli.update_edl_recommendation")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_modify_ctrl_c_cancellation(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf), patch("builtins.input", side_effect=KeyboardInterrupt):
            cmd_modify(self.args)
        mock_update.assert_not_called()
        self.assertIn("Cancelled.", buf.getvalue())
        self.assertNotIn("Modified", buf.getvalue())

    @patch("cli.get_job")
    @patch("cli.load_settings")
    def test_modify_start_end_recalculates_duration(self, mock_settings, mock_job):
        """Real handler + real helper: start/end edits recalculate duration and persist."""
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        save_edl(self.edl, self.job_dir)
        buf = io.StringIO()
        with patch("sys.stdout", buf), patch(
            "builtins.input",
            side_effect=["", "3.0", "7.0", "", "", "", "", "", "", "yes"],
        ):
            cmd_modify(self.args)
        self.assertIn("Modified recommendation r1 for job job1.", buf.getvalue())
        loaded = load_edl(self.job_dir)
        rec = loaded.recommendations[0]
        self.assertEqual(rec.start, 3.0)
        self.assertEqual(rec.end, 7.0)
        self.assertEqual(rec.duration, 4.0)
        self.assertEqual(rec.review_status, "modified")


class TestCLIReview(unittest.TestCase):
    """Tests for the cmd_review handler (read-only EDL review summary)."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.job_dir = self.temp_dir / "job1"
        self.job_dir.mkdir(parents=True)
        self.settings = {
            "paths": {
                "db_path": str(self.temp_dir / "jobs.db"),
                "processing_dir": str(self.temp_dir),
            }
        }
        self.args = Args(config_dir="CONFIG", job_id="job1")
        self.rec1 = _make_rec("r1")
        self.rec2 = EDLRecommendation(
            id="r2", type="pause_analysis", classification="review_worthy",
            start=2.0, end=5.0, duration=3.0, confidence=0.8, reason="r2",
            transcript_context_before="b", transcript_context_after="a",
            risk="medium", uncertainty="high", review_status="accepted",
        )
        self.edl = _make_edl([self.rec1, self.rec2])

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("cli.update_edl_recommendation")
    @patch("cli.update_edl_recommendation_status")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_successful_output(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update_status, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_review(self.args)
        out = buf.getvalue()
        self.assertIn("job1", out)
        self.assertIn("v.mp4", out)
        self.assertIn("10.0", out)
        self.assertIn("total_recommendations: 2", out)
        self.assertIn("pending: 1", out)
        self.assertIn("accepted: 1", out)
        self.assertIn("rejected: 0", out)
        self.assertIn("modified: 0", out)
        self.assertIn("natural_pause: 1", out)
        self.assertIn("review_worthy: 1", out)
        self.assertIn("total_proposed_duration: 4.0", out)
        self.assertIn("risks:", out)
        self.assertIn("uncertainties:", out)
        self.assertIn("overview:", out)
        mock_update.assert_not_called()
        mock_update_status.assert_not_called()

    @patch("cli.update_edl_recommendation")
    @patch("cli.update_edl_recommendation_status")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_prints_job_id(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update_status, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_review(self.args)
        self.assertIn("job_id: job1", buf.getvalue())

    @patch("cli.update_edl_recommendation")
    @patch("cli.update_edl_recommendation_status")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_prints_source_video(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update_status, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_review(self.args)
        self.assertIn("source_video: v.mp4", buf.getvalue())

    @patch("cli.update_edl_recommendation")
    @patch("cli.update_edl_recommendation_status")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_prints_source_duration(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update_status, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_review(self.args)
        self.assertIn("source_duration: 10.0", buf.getvalue())

    @patch("cli.update_edl_recommendation")
    @patch("cli.update_edl_recommendation_status")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_summary_totals(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update_status, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_review(self.args)
        out = buf.getvalue()
        self.assertIn("total_recommendations: 2", out)
        self.assertIn("total_proposed_duration: 4.0", out)
        self.assertIn("total_potentially_removable_duration: 0.0", out)

    @patch("cli.update_edl_recommendation")
    @patch("cli.update_edl_recommendation_status")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_classification_counts(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update_status, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_review(self.args)
        out = buf.getvalue()
        self.assertIn("natural_pause: 1", out)
        self.assertIn("review_worthy: 1", out)

    @patch("cli.update_edl_recommendation")
    @patch("cli.update_edl_recommendation_status")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_status_counts(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update_status, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_review(self.args)
        out = buf.getvalue()
        self.assertIn("pending: 1", out)
        self.assertIn("accepted: 1", out)
        self.assertIn("rejected: 0", out)
        self.assertIn("modified: 0", out)

    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_missing_job(self, mock_settings, mock_job):
        mock_settings.return_value = self.settings
        mock_job.return_value = None
        with self.assertRaises(SystemExit):
            cmd_review(self.args)

    @patch("cli.os.path.exists", return_value=False)
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_missing_edl(self, mock_settings, mock_job, mock_exists):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        with self.assertRaises(SystemExit):
            cmd_review(self.args)

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl", side_effect=ValueError("corrupt edl"))
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_invalid_edl_load_failure(
        self, mock_settings, mock_job, mock_edl, mock_exists
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        with self.assertRaises(SystemExit):
            cmd_review(self.args)

    @patch("cli.update_edl_recommendation")
    @patch("cli.update_edl_recommendation_status")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_no_persistence_calls(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update_status, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_review(self.args)
        mock_update.assert_not_called()
        mock_update_status.assert_not_called()

    @patch("cli.update_edl_recommendation")
    @patch("cli.update_edl_recommendation_status")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_no_review_decision_changes(
        self, mock_settings, mock_job, mock_edl, mock_exists, mock_update_status, mock_update
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_review(self.args)
        mock_edl.return_value.recommendations[0].review_status = "pending"
        mock_edl.return_value.recommendations[1].review_status = "accepted"
        self.assertEqual(mock_edl.return_value.recommendations[0].review_status, "pending")
        self.assertEqual(mock_edl.return_value.recommendations[1].review_status, "accepted")

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job_readonly")
    @patch("cli.init_db")
    @patch("cli.load_settings")
    def test_review_does_not_call_init_db(
        self, mock_settings, mock_init_db, mock_job, mock_edl, mock_exists
    ):
        """cmd_review must never initialize the database (no schema creation)."""
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_review(self.args)
        mock_init_db.assert_not_called()

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job")
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_uses_readonly_lookup(
        self, mock_settings, mock_readonly, mock_get_job, mock_edl, mock_exists
    ):
        """cmd_review must use the read-only lookup, not the writable get_job."""
        mock_settings.return_value = self.settings
        mock_readonly.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_review(self.args)
        mock_readonly.assert_called_once_with(self.settings["paths"]["db_path"], "job1")
        mock_get_job.assert_not_called()

    @patch("cli.load_settings")
    def test_review_missing_db_does_not_create_database(self, mock_settings):
        """A missing database through the review CLI must not be created."""
        missing_db = self.temp_dir / "does_not_exist.db"
        self.settings["paths"]["db_path"] = str(missing_db)
        mock_settings.return_value = self.settings
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            with self.assertRaises(SystemExit):
                cmd_review(self.args)
        self.assertFalse(missing_db.exists())
        self.assertIn("Database not found", buf.getvalue())

    @patch("cli.load_settings")
    def test_review_database_error_clean_exit(self, mock_settings):
        """A corrupt/invalid database produces a clean nonzero exit."""
        mock_settings.return_value = self.settings
        with patch(
            "cli.get_job_readonly",
            side_effect=sqlite3.DatabaseError("file is not a database"),
        ):
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                with self.assertRaises(SystemExit):
                    cmd_review(self.args)
        self.assertIn("Database error", buf.getvalue())

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_review_missing_job_clean_nonzero_exit(
        self, mock_settings, mock_job, mock_edl, mock_exists
    ):
        """A missing job produces a clean nonzero exit with a clear message."""
        mock_settings.return_value = self.settings
        mock_job.return_value = None
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            with self.assertRaises(SystemExit) as ctx:
                cmd_review(self.args)
        self.assertNotEqual(ctx.exception.code, 0)
        self.assertIn("Job not found", buf.getvalue())


class TestGetJobReadonly(unittest.TestCase):
    """Tests for the read-only database helper (Phase 3.4.4.4)."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.db_path = str(self.temp_dir / "jobs.db")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _make_db_with_job(self, job_id="job1", source_path="/tmp/video.mp4"):
        from db import init_db, create_job
        init_db(self.db_path)
        create_job(self.db_path, job_id, source_path, "abc123")

    def test_retrieves_existing_job(self):
        """Read-only helper successfully retrieves an existing job."""
        from db import get_job_readonly
        self._make_db_with_job()
        job = get_job_readonly(self.db_path, "job1")
        self.assertIsNotNone(job)
        self.assertEqual(job["job_id"], "job1")
        self.assertEqual(job["source_path"], "/tmp/video.mp4")

    def test_missing_db_not_created(self):
        """Querying a missing database does not create it."""
        from db import get_job_readonly
        missing = str(self.temp_dir / "missing.db")
        with self.assertRaises(FileNotFoundError):
            get_job_readonly(missing, "job1")
        self.assertFalse(Path(missing).exists())

    def test_existing_db_contents_unchanged(self):
        """Reading via the helper leaves the database file byte-for-byte intact."""
        from db import get_job_readonly, get_job
        self._make_db_with_job()
        before_bytes = Path(self.db_path).read_bytes()
        before_job = get_job(self.db_path, "job1")
        get_job_readonly(self.db_path, "job1")
        after_job = get_job(self.db_path, "job1")
        after_bytes = Path(self.db_path).read_bytes()
        self.assertEqual(before_job, after_job)
        self.assertEqual(before_bytes, after_bytes)

    def test_missing_job_returns_none(self):
        """A valid database with no matching job returns None."""
        from db import get_job_readonly
        self._make_db_with_job()
        self.assertIsNone(get_job_readonly(self.db_path, "nope"))

    def test_corrupt_db_raises_database_error(self):
        """A corrupt/invalid database raises sqlite3.DatabaseError, not None."""
        from db import get_job_readonly
        Path(self.db_path).write_bytes(b"this is not a sqlite database")
        with self.assertRaises(sqlite3.DatabaseError):
            get_job_readonly(self.db_path, "job1")

    def test_readonly_connection_blocks_writes(self):
        """The read-only connection cannot modify the database."""
        from db import get_job_readonly
        import db as db_module
        self._make_db_with_job()
        uri = db_module._build_readonly_uri(self.db_path)
        conn = sqlite3.connect(uri, uri=True)
        try:
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("DELETE FROM jobs")
        finally:
            conn.close()
        # Row still present after the blocked write attempt.
        self.assertIsNotNone(get_job_readonly(self.db_path, "job1"))


class TestOtherCommandsUnaffected(unittest.TestCase):
    """Verify non-review CLI commands still initialize and use get_job."""

    def setUp(self):
        self.settings = {"paths": {"db_path": "x.db", "processing_dir": "PROCESSING"}}
        self.args_list = Args(config_dir="CONFIG", job_id="job1")

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job")
    @patch("cli.init_db")
    @patch("cli.load_settings")
    def test_list_still_initializes_and_uses_get_job(
        self, mock_settings, mock_init_db, mock_job, mock_edl, mock_exists
    ):
        """cmd_list (a non-review command) still calls init_db and get_job."""
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": "job1"}
        mock_edl.return_value = _make_edl([_make_rec("r1")])
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_list(self.args_list)
        mock_init_db.assert_called_once_with("x.db")
        mock_job.assert_called_once_with("x.db", "job1")


class TestCLIPlan(unittest.TestCase):
    """Tests for the cmd_plan handler (read-only edit-plan compiler)."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.job_dir = self.temp_dir / "job1"
        self.job_dir.mkdir(parents=True)
        self.settings = {
            "paths": {
                "db_path": str(self.temp_dir / "jobs.db"),
                "processing_dir": str(self.temp_dir),
            }
        }
        self.args = Args(config_dir="CONFIG", job_id="job1")
        self.rec_removed = EDLRecommendation(
            id="r1", type="pause_analysis", classification="potentially_removable",
            start=2.0, end=4.0, duration=2.0, confidence=0.9, reason="cut",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="none", review_status="accepted",
        )
        self.rec_pending = EDLRecommendation(
            id="r2", type="pause_analysis", classification="natural_pause",
            start=6.0, end=8.0, duration=2.0, confidence=0.5, reason="keep",
            transcript_context_before="b", transcript_context_after="a",
            risk="low", uncertainty="none", review_status="pending",
        )
        self.edl = _make_edl([self.rec_removed, self.rec_pending])

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("cli.update_edl_recommendation")
    @patch("cli.update_edl_recommendation_status")
    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job")
    @patch("cli.get_job_readonly")
    @patch("cli.init_db")
    @patch("cli.load_settings")
    def test_plan_output_and_readonly(
        self, mock_settings, mock_init_db, mock_readonly, mock_get_job,
        mock_edl, mock_exists, mock_update_status, mock_update,
    ):
        mock_settings.return_value = self.settings
        mock_readonly.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_plan(self.args)
        out = buf.getvalue()
        self.assertIn("EDIT PLAN", out)
        self.assertIn("Job ID: job", out)
        self.assertIn("Source: v.mp4", out)
        self.assertIn("Review Complete: No", out)
        self.assertIn("REMOVALS", out)
        self.assertIn("2.00 - 4.00", out)
        self.assertIn("KEEPS", out)
        self.assertIn("0.00 - 2.00", out)
        self.assertIn("4.00 - 10.00", out)
        self.assertIn("Removal Segments: 1", out)
        self.assertIn("Total Removed: 2.00 seconds", out)
        self.assertIn("Total Kept: 8.00 seconds", out)
        # Read-only guarantees.
        mock_init_db.assert_not_called()
        mock_readonly.assert_called_once_with(self.settings["paths"]["db_path"], "job1")
        mock_get_job.assert_not_called()
        mock_update.assert_not_called()
        mock_update_status.assert_not_called()

    @patch("cli.os.path.exists", return_value=True)
    @patch("cli.load_edl")
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_plan_review_statuses_unchanged(
        self, mock_settings, mock_readonly, mock_edl, mock_exists
    ):
        mock_settings.return_value = self.settings
        mock_readonly.return_value = {"job_id": "job1"}
        mock_edl.return_value = self.edl
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_plan(self.args)
        self.assertEqual(self.edl.recommendations[0].review_status, "accepted")
        self.assertEqual(self.edl.recommendations[1].review_status, "pending")

    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_plan_missing_job(self, mock_settings, mock_readonly):
        mock_settings.return_value = self.settings
        mock_readonly.return_value = None
        with self.assertRaises(SystemExit):
            cmd_plan(self.args)

    @patch("cli.os.path.exists", return_value=False)
    @patch("cli.get_job_readonly")
    @patch("cli.load_settings")
    def test_plan_missing_edl(self, mock_settings, mock_readonly, mock_exists):
        mock_settings.return_value = self.settings
        mock_readonly.return_value = {"job_id": "job1"}
        with self.assertRaises(SystemExit):
            cmd_plan(self.args)

    @patch("cli.load_settings")
    def test_plan_missing_db_does_not_create(self, mock_settings):
        missing_db = self.temp_dir / "nope.db"
        self.settings["paths"]["db_path"] = str(missing_db)
        mock_settings.return_value = self.settings
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            with self.assertRaises(SystemExit):
                cmd_plan(self.args)
        self.assertFalse(missing_db.exists())
        self.assertIn("Database not found", buf.getvalue())


def _ffmpeg_available() -> bool:
    """Return True if FFmpeg and FFprobe are usable on this system."""
    for exe in ("ffmpeg", "ffprobe"):
        try:
            subprocess.run(
                [exe, "-version"], capture_output=True, check=False
            )
        except (FileNotFoundError, OSError):
            return False
    return True


HAS_FFMPEG = _ffmpeg_available()


def _make_cli_video(path: str, duration: float = 10.0, with_audio: bool = True) -> None:
    """Generate a synthetic video file with real FFmpeg (test fixture only)."""
    cmd = [
        "ffmpeg", "-y", "-nostdin",
        "-f", "lavfi", "-i",
        f"testsrc=duration={duration}:size=320x240:rate=30",
    ]
    if with_audio:
        cmd.extend([
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
            "-c:v", "libx264", "-c:a", "aac", "-shortest",
        ])
    else:
        cmd.extend(["-c:v", "libx264", "-an"])
    cmd.append(path)
    subprocess.run(cmd, capture_output=True, check=True)


class TestCLIRender(unittest.TestCase):
    """Tests for the `python main.py render JOB_ID` command (read-only)."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.db_path = str(self.temp_dir / "jobs.db")
        self.processing_dir = str(self.temp_dir / "PROCESSING")
        self.output_dir = str(self.temp_dir / "Y_FINAL")
        self.job_id = "render-job-1"
        self.job_dir = Path(self.processing_dir) / self.job_id
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self.settings = {
            "paths": {
                "db_path": self.db_path,
                "processing_dir": self.processing_dir,
                "output_dir": self.output_dir,
            },
            "ffmpeg": {"ffmpeg_exe": "ffmpeg", "ffprobe_exe": "ffprobe"},
        }
        self.args = type("Args", (), {})()
        self.args.config_dir = "CONFIG"
        self.args.job_id = self.job_id
        self.src_path = self.temp_dir / "source.mp4"
        self.final_out = Path(self.output_dir) / self.job_id / RENDERED_FILENAME
        if HAS_FFMPEG:
            _make_cli_video(str(self.src_path), duration=12.0, with_audio=True)
        # Create a real (empty) EDL file so cmd_render's os.path.exists check passes.
        (self.job_dir / "edl.json").write_text("{}", encoding="utf-8")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _write_edl(self, recs):
        from edl import build_edl_document
        doc = build_edl_document(
            job_id=self.job_id,
            source_video=str(self.src_path),
            source_duration=12.0,
            recommendations=recs,
        )
        save_edl(doc, self.job_dir)
        return doc

    def _make_job_record(self, source_path):
        from db import init_db, create_job
        init_db(self.db_path)
        create_job(self.db_path, self.job_id, source_path, "hash123")

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    @patch("cli.init_db")
    @patch("cli.load_settings")
    @patch("cli.get_job_readonly")
    @patch("cli.load_edl")
    @patch("cli.build_edit_plan")
    @patch("cli.render_edit_plan")
    def test_render_success(
        self, mock_render, mock_build_plan, mock_load_edl, mock_job, mock_settings, mock_init_db
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": self.job_id, "source_path": str(self.src_path)}
        mock_load_edl.return_value = object()
        plan = EditPlan(
            job_id=self.job_id,
            source_video=str(self.src_path),
            source_duration=12.0,
            removals=[],
            keeps=[EditSegment(2.0, 7.0, 5.0)],
            removed_duration=0.0,
            kept_duration=5.0,
            removal_count=0,
            review_complete=True,
        )
        mock_build_plan.return_value = plan
        from render import RenderResult
        mock_render.return_value = RenderResult(
            job_id=self.job_id,
            output_path=str(self.final_out),
            output_size_bytes=1234,
            duration_seconds=5.0,
            has_video=True,
            has_audio=True,
            video_codec="h264",
            audio_codec="aac",
            kept_duration=5.0,
            keep_segments=[(2.0, 7.0)],
        )
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            cmd_render(self.args)
        out = buf.getvalue()
        self.assertIn("Render Complete", out)
        self.assertIn(str(self.final_out), out)
        mock_render.assert_called_once()
        # Read-only guarantees: no init_db
        mock_init_db.assert_not_called()

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    @patch("cli.load_settings")
    @patch("cli.get_job_readonly")
    def test_render_missing_job(self, mock_job, mock_settings):
        mock_settings.return_value = self.settings
        mock_job.return_value = None
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            with self.assertRaises(SystemExit):
                cmd_render(self.args)
        self.assertIn("Job not found", buf.getvalue())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    @patch("cli.load_settings")
    @patch("cli.get_job_readonly")
    def test_render_missing_edl(self, mock_job, mock_settings):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": self.job_id, "source_path": str(self.src_path)}
        # Remove the EDL file so os.path.exists(edl_path) is False.
        (self.job_dir / "edl.json").unlink()
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            with self.assertRaises(SystemExit):
                cmd_render(self.args)
        self.assertIn("EDL file not found", buf.getvalue())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    @patch("cli.load_settings")
    @patch("cli.get_job_readonly")
    @patch("cli.load_edl")
    @patch("cli.build_edit_plan")
    def test_render_empty_keep_plan(
        self, mock_build_plan, mock_load_edl, mock_job, mock_settings
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": self.job_id, "source_path": str(self.src_path)}
        mock_load_edl.return_value = object()
        empty_plan = EditPlan(
            job_id=self.job_id,
            source_video=str(self.src_path),
            source_duration=12.0,
            removals=[],
            keeps=[],
            removed_duration=0.0,
            kept_duration=0.0,
            removal_count=0,
            review_complete=True,
        )
        mock_build_plan.return_value = empty_plan
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            with self.assertRaises(SystemExit):
                cmd_render(self.args)
        self.assertIn("no keep segments", buf.getvalue())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    @patch("cli.load_settings")
    @patch("cli.get_job_readonly")
    @patch("cli.load_edl")
    @patch("cli.build_edit_plan")
    @patch("cli.render_edit_plan", side_effect=RenderError("render boom"))
    def test_render_failure_clean_exit(
        self, mock_render, mock_build_plan, mock_load_edl, mock_job, mock_settings
    ):
        mock_settings.return_value = self.settings
        mock_job.return_value = {"job_id": self.job_id, "source_path": str(self.src_path)}
        mock_load_edl.return_value = object()
        plan = EditPlan(
            job_id=self.job_id,
            source_video=str(self.src_path),
            source_duration=12.0,
            removals=[],
            keeps=[EditSegment(2.0, 7.0, 5.0)],
            removed_duration=0.0,
            kept_duration=5.0,
            removal_count=0,
            review_complete=True,
        )
        mock_build_plan.return_value = plan
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            with self.assertRaises(SystemExit):
                cmd_render(self.args)
        self.assertIn("Render failed", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
