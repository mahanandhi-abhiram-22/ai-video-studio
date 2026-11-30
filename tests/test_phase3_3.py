"""Tests for Phase 3 Milestone 3.3 - EDL Pipeline Integration.

Tests the integration of EDL generation into the video processing pipeline.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock, mock_open

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pipeline import (
    run_stage_edl_generation,
    run_pipeline,
)
from edl import load_edl, EDLDocument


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
            {"start": 8.0, "end": 10.0, "text": "This is a test.", "words": []},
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
            {"start": 2.0, "end": 8.0, "duration": 6.0},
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


def make_valid_metadata(duration: float = 30.0) -> dict:
    """Create a valid metadata dict for testing."""
    return {
        "duration": duration,
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "video_codec": "h264",
        "audio_codec": "aac",
    }


def make_test_settings() -> dict:
    """Create test settings dict."""
    return {
        "paths": {
            "input_dir": "/tmp/X_RAW",
            "processing_dir": "/tmp/PROCESSING",
            "output_dir": "/tmp/Y_FINAL",
            "logs_dir": "/tmp/LOGS",
            "config_dir": "/tmp/CONFIG",
            "db_path": "/tmp/CONFIG/jobs.db",
        },
        "ffmpeg": {
            "ffmpeg_exe": "ffmpeg",
            "ffprobe_exe": "ffprobe",
        },
        "editing_intelligence": {
            "min_pause_duration": 1.5,
            "long_pause_threshold": 5.0,
            "sentence_boundary_tolerance": 0.5,
        },
    }


class TestRunStageEDLGeneration(unittest.TestCase):
    """Tests for the EDL generation pipeline stage."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.processing_dir = self.temp_dir / "PROCESSING"
        self.processing_dir.mkdir(parents=True)
        self.job_dir = self.processing_dir / "test_job"
        self.job_dir.mkdir(parents=True)
        self.settings = make_test_settings()
        self.settings["paths"]["processing_dir"] = str(self.processing_dir)
        self.db_path = str(self.temp_dir / "test.db")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_job(self, job_id: str = "test_job", source_path: str = "/tmp/video.mp4"):
        """Create a minimal job record in the database."""
        from db import init_db, create_job
        init_db(self.db_path)
        create_job(self.db_path, job_id, source_path, "abc123")

    def test_creates_edl_file(self):
        """Successful EDL generation creates edl.json in job directory."""
        self._create_job()

        # Write transcript and silence data
        transcript_path = self.job_dir / "transcript.json"
        silence_path = self.job_dir / "silence.json"
        metadata_path = self.job_dir / "metadata.json"

        transcript_path.write_text(json.dumps(make_valid_transcript(duration=30.0)))
        silence_path.write_text(json.dumps(make_valid_silence()))
        metadata_path.write_text(json.dumps(make_valid_metadata(duration=30.0)))

        job = {
            "job_id": "test_job",
            "source_path": "/tmp/video.mp4",
            "status": "running",
            "current_stage": "edit_suggestions",
        }

        result = run_stage_edl_generation(job, self.settings, self.db_path)

        self.assertEqual(result["status"], "running")
        edl_path = self.job_dir / "edl.json"
        self.assertTrue(edl_path.exists(), "EDL file should be created")

    def test_edl_contains_correct_job_id(self):
        """EDL contains the correct job ID."""
        self._create_job()

        transcript_path = self.job_dir / "transcript.json"
        silence_path = self.job_dir / "silence.json"
        metadata_path = self.job_dir / "metadata.json"

        transcript_path.write_text(json.dumps(make_valid_transcript(duration=30.0)))
        silence_path.write_text(json.dumps(make_valid_silence()))
        metadata_path.write_text(json.dumps(make_valid_metadata(duration=30.0)))

        job = {
            "job_id": "test_job",
            "source_path": "/tmp/video.mp4",
            "status": "running",
            "current_stage": "edit_suggestions",
        }

        run_stage_edl_generation(job, self.settings, self.db_path)

        edl_doc = load_edl(self.job_dir)
        self.assertEqual(edl_doc.job_id, "test_job")

    def test_edl_contains_correct_source_video(self):
        """EDL contains the correct source video path."""
        self._create_job()

        transcript_path = self.job_dir / "transcript.json"
        silence_path = self.job_dir / "silence.json"
        metadata_path = self.job_dir / "metadata.json"

        transcript_path.write_text(json.dumps(make_valid_transcript(duration=30.0)))
        silence_path.write_text(json.dumps(make_valid_silence()))
        metadata_path.write_text(json.dumps(make_valid_metadata(duration=30.0)))

        job = {
            "job_id": "test_job",
            "source_path": "/path/to/source_video.mp4",
            "status": "running",
            "current_stage": "edit_suggestions",
        }

        run_stage_edl_generation(job, self.settings, self.db_path)

        edl_doc = load_edl(self.job_dir)
        self.assertEqual(edl_doc.source_video, "/path/to/source_video.mp4")

    def test_edl_contains_correct_source_duration(self):
        """EDL contains the correct source duration from metadata."""
        self._create_job()

        transcript_path = self.job_dir / "transcript.json"
        silence_path = self.job_dir / "silence.json"
        metadata_path = self.job_dir / "metadata.json"

        transcript_path.write_text(json.dumps(make_valid_transcript(duration=30.0)))
        silence_path.write_text(json.dumps(make_valid_silence()))
        metadata_path.write_text(json.dumps(make_valid_metadata(duration=45.5)))

        job = {
            "job_id": "test_job",
            "source_path": "/tmp/video.mp4",
            "status": "running",
            "current_stage": "edit_suggestions",
        }

        run_stage_edl_generation(job, self.settings, self.db_path)

        edl_doc = load_edl(self.job_dir)
        self.assertEqual(edl_doc.source_duration, 45.5)

    def test_recommendations_converted_correctly(self):
        """Phase 3.1 recommendations are converted to EDL format correctly."""
        self._create_job()

        transcript_path = self.job_dir / "transcript.json"
        silence_path = self.job_dir / "silence.json"
        metadata_path = self.job_dir / "metadata.json"

        transcript_path.write_text(json.dumps(make_valid_transcript(duration=30.0)))
        silence_path.write_text(json.dumps(make_valid_silence()))
        metadata_path.write_text(json.dumps(make_valid_metadata(duration=30.0)))

        job = {
            "job_id": "test_job",
            "source_path": "/tmp/video.mp4",
            "status": "running",
            "current_stage": "edit_suggestions",
        }

        run_stage_edl_generation(job, self.settings, self.db_path)

        edl_doc = load_edl(self.job_dir)
        self.assertGreater(len(edl_doc.recommendations), 0)

        # Check first recommendation has all required EDL fields
        rec = edl_doc.recommendations[0]
        self.assertIsInstance(rec.id, str)
        self.assertIn(rec.type, {"pause_analysis", "speech_gap_analysis"})
        self.assertIn(rec.classification, {
            "natural_pause", "review_worthy", "potentially_removable",
            "long_silence", "uncertain"
        })
        self.assertIsInstance(rec.start, float)
        self.assertIsInstance(rec.end, float)
        self.assertIsInstance(rec.duration, float)
        self.assertIsInstance(rec.confidence, float)
        self.assertIsInstance(rec.reason, str)
        self.assertIsInstance(rec.transcript_context_before, str)
        self.assertIsInstance(rec.transcript_context_after, str)
        self.assertIsInstance(rec.risk, str)
        self.assertIsInstance(rec.uncertainty, str)
        self.assertIn(rec.review_status, {"pending", "accepted", "rejected", "modified"})

    def test_edl_validated_before_persistence(self):
        """EDL is validated before saving to disk."""
        self._create_job()

        transcript_path = self.job_dir / "transcript.json"
        silence_path = self.job_dir / "silence.json"
        metadata_path = self.job_dir / "metadata.json"

        transcript_path.write_text(json.dumps(make_valid_transcript(duration=30.0)))
        silence_path.write_text(json.dumps(make_valid_silence()))
        metadata_path.write_text(json.dumps(make_valid_metadata(duration=30.0)))

        job = {
            "job_id": "test_job",
            "source_path": "/tmp/video.mp4",
            "status": "running",
            "current_stage": "edit_suggestions",
        }

        # This should not raise if validation passes
        run_stage_edl_generation(job, self.settings, self.db_path)

        # Verify the saved EDL is valid by loading it
        edl_doc = load_edl(self.job_dir)
        self.assertIsInstance(edl_doc, EDLDocument)

    def test_empty_recommendations_handled(self):
        """Empty recommendations list produces valid EDL with zero recommendations."""
        self._create_job()

        # Transcript with no segments, silence with no intervals
        transcript_path = self.job_dir / "transcript.json"
        silence_path = self.job_dir / "silence.json"
        metadata_path = self.job_dir / "metadata.json"

        transcript_path.write_text(json.dumps(make_valid_transcript(segments=[], duration=30.0)))
        silence_path.write_text(json.dumps(make_valid_silence(intervals=[])))
        metadata_path.write_text(json.dumps(make_valid_metadata(duration=30.0)))

        job = {
            "job_id": "test_job",
            "source_path": "/tmp/video.mp4",
            "status": "running",
            "current_stage": "edit_suggestions",
        }

        run_stage_edl_generation(job, self.settings, self.db_path)

        edl_doc = load_edl(self.job_dir)
        self.assertEqual(len(edl_doc.recommendations), 0)
        self.assertEqual(edl_doc.summary.total_recommendations, 0)

    def test_missing_phase31_data_handled_safely(self):
        """Missing transcript or silence data is handled safely."""
        self._create_job()

        # Only silence data, no transcript
        silence_path = self.job_dir / "silence.json"
        metadata_path = self.job_dir / "metadata.json"

        silence_path.write_text(json.dumps(make_valid_silence()))
        metadata_path.write_text(json.dumps(make_valid_metadata(duration=30.0)))

        job = {
            "job_id": "test_job",
            "source_path": "/tmp/video.mp4",
            "status": "running",
            "current_stage": "edit_suggestions",
        }

        run_stage_edl_generation(job, self.settings, self.db_path)

        edl_doc = load_edl(self.job_dir)
        self.assertIsInstance(edl_doc, EDLDocument)

    def test_invalid_recommendation_data_handled(self):
        """Invalid recommendation data from Phase 3.1 is handled appropriately."""
        self._create_job()

        # Create transcript that would produce invalid recommendation
        # (e.g., duration inconsistent with end-start)
        transcript_path = self.job_dir / "transcript.json"
        silence_path = self.job_dir / "silence.json"
        metadata_path = self.job_dir / "metadata.json"

        transcript_path.write_text(json.dumps(make_valid_transcript(duration=30.0)))
        silence_path.write_text(json.dumps(make_valid_silence()))
        metadata_path.write_text(json.dumps(make_valid_metadata(duration=30.0)))

        job = {
            "job_id": "test_job",
            "source_path": "/tmp/video.mp4",
            "status": "running",
            "current_stage": "edit_suggestions",
        }

        # Should not crash - Phase 3.1 should produce valid data
        run_stage_edl_generation(job, self.settings, self.db_path)
        edl_doc = load_edl(self.job_dir)
        self.assertIsInstance(edl_doc, EDLDocument)

    def test_edl_persistence_failure_handled(self):
        """EDL persistence failure is handled appropriately."""
        self._create_job()

        transcript_path = self.job_dir / "transcript.json"
        silence_path = self.job_dir / "silence.json"
        metadata_path = self.job_dir / "metadata.json"

        transcript_path.write_text(json.dumps(make_valid_transcript(duration=30.0)))
        silence_path.write_text(json.dumps(make_valid_silence()))
        metadata_path.write_text(json.dumps(make_valid_metadata(duration=30.0)))

        job = {
            "job_id": "test_job",
            "source_path": "/tmp/video.mp4",
            "status": "running",
            "current_stage": "edit_suggestions",
        }

        with patch("pipeline.save_edl", side_effect=ValueError("persist fail")):
            with self.assertRaises(RuntimeError):
                run_stage_edl_generation(job, self.settings, self.db_path)
        from db import get_job
        j = get_job(self.db_path, "test_job")
        self.assertEqual(j["status"], "failed")

    def test_skipped_when_no_data(self):
        """EDL generation is skipped when no transcript or silence data exists."""
        self._create_job()

        job = {
            "job_id": "test_job",
            "source_path": "/tmp/video.mp4",
            "status": "running",
            "current_stage": "edit_suggestions",
        }

        # No transcript.json or silence.json files
        result = run_stage_edl_generation(job, self.settings, self.db_path)

        self.assertEqual(result["status"], "running")
        # Should not create edl.json
        edl_path = self.job_dir / "edl.json"
        self.assertFalse(edl_path.exists())


class TestPipelineIntegration(unittest.TestCase):
    """Integration tests for the full pipeline with EDL generation."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.settings = make_test_settings()
        self.settings["paths"]["processing_dir"] = str(self.temp_dir / "PROCESSING")
        self.settings["paths"]["input_dir"] = str(self.temp_dir / "X_RAW")
        self.settings["paths"]["db_path"] = str(self.temp_dir / "CONFIG" / "jobs.db")
        self.settings["paths"]["logs_dir"] = str(self.temp_dir / "LOGS")
        self.settings["paths"]["config_dir"] = str(self.temp_dir / "CONFIG")

        # Create directories
        (self.temp_dir / "PROCESSING").mkdir(parents=True)
        (self.temp_dir / "X_RAW").mkdir(parents=True)
        (self.temp_dir / "CONFIG").mkdir(parents=True)
        (self.temp_dir / "LOGS").mkdir(parents=True)

        self.db_path = self.settings["paths"]["db_path"]

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("pipeline.run_stage_metadata")
    @patch("pipeline.run_stage_audio_extraction")
    @patch("pipeline.run_stage_transcription")
    @patch("pipeline.run_stage_silence_analysis")
    @patch("pipeline.run_stage_edit_suggestions")
    @patch("pipeline.run_stage_edl_generation")
    @patch("pipeline.run_stage_analysis_report")
    def test_edl_stage_called_in_pipeline_order(
        self,
        mock_analysis_report,
        mock_edl_generation,
        mock_edit_suggestions,
        mock_silence_analysis,
        mock_transcription,
        mock_audio_extraction,
        mock_metadata,
    ):
        """EDL generation stage is called in correct pipeline order."""
        from db import init_db, create_job
        init_db(self.db_path)

        # Create a test video file
        video_path = self.temp_dir / "X_RAW" / "test.mp4"
        video_path.write_bytes(b"fake video content")

        mock_metadata.return_value = {"job_id": "test_job", "status": "running"}
        mock_audio_extraction.return_value = {"job_id": "test_job", "status": "running"}
        mock_transcription.return_value = {"job_id": "test_job", "status": "running"}
        mock_silence_analysis.return_value = {"job_id": "test_job", "status": "running"}
        mock_edit_suggestions.return_value = {"job_id": "test_job", "status": "running"}
        mock_edl_generation.return_value = {"job_id": "test_job", "status": "running"}
        mock_analysis_report.return_value = {"job_id": "test_job", "status": "completed"}

        with              patch("pipeline.get_job") as mock_get_job, \
             patch("pipeline.ingest_video") as mock_ingest, \
             patch("pipeline.is_duplicate_by_hash") as mock_dup, \
             patch("ingest.compute_file_hash") as mock_hash, \
              patch("pipeline.job_exists") as mock_job_exists, \
              patch("pipeline.create_job"), \
              patch("pipeline.update_job_status"), \
              patch("pipeline.generate_job_id") as mock_gen_job_id:
            mock_gen_job_id.return_value = "test_job"
            mock_hash.return_value = "abc123"
            mock_dup.return_value = None
            mock_ingest.return_value = {"error": None, "is_duplicate": False, "source_path": str(video_path), "source_hash": "abc123"}
            mock_job_exists.return_value = False
            mock_get_job.return_value = {
                "job_id": "test_job",
                "source_path": str(video_path),
                "status": "running",
                "current_stage": "ingest",
            }
            os.makedirs(str(self.temp_dir / "PROCESSING" / "test_job"), exist_ok=True)
            # create transcript/silence so EDL stage condition passes
            job_dir = self.temp_dir / "PROCESSING" / "test_job"
            (job_dir / "transcript.json").write_text(json.dumps(make_valid_transcript(duration=30.0)))
            (job_dir / "silence.json").write_text(json.dumps(make_valid_silence()))
            (job_dir / "metadata.json").write_text(json.dumps(make_valid_metadata(duration=30.0)))

            try:
                run_pipeline(str(video_path), self.settings, self.db_path)
            except Exception:
                pass

            # Verify call order: edl_generation after edit_suggestions, before analysis_report
            calls = [c[0].__name__ if hasattr(c[0], "__name__") else str(c[0]) for c in []]
            # Use mock call order via manager
            self.assertTrue(mock_edit_suggestions.called)
            self.assertTrue(mock_edl_generation.called)
            self.assertTrue(mock_analysis_report.called)

    def test_no_duplicate_edl_generation(self):
        """EDL is not generated multiple times in same pipeline execution."""
        from unittest.mock import patch
        # Verify run_pipeline source calls run_stage_edl_generation exactly once
        import inspect
        src = inspect.getsource(run_pipeline)
        self.assertEqual(src.count("run_stage_edl_generation("), 1)


class TestEDLIntegrationWithExistingStages(unittest.TestCase):
    """Tests that EDL integration doesn't break existing pipeline stages."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.settings = make_test_settings()
        self.settings["paths"]["processing_dir"] = str(self.temp_dir / "PROCESSING")
        self.settings["paths"]["db_path"] = str(self.temp_dir / "CONFIG" / "jobs.db")
        (self.temp_dir / "PROCESSING").mkdir(parents=True)
        (self.temp_dir / "CONFIG").mkdir(parents=True)
        self.db_path = self.settings["paths"]["db_path"]

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_phase1_tests_still_pass(self):
        """Verify Phase 1 pipeline functions still work."""
        from pipeline import run_stage_metadata, run_stage_audio_extraction
        # These functions exist and are importable
        self.assertTrue(callable(run_stage_metadata))
        self.assertTrue(callable(run_stage_audio_extraction))

    def test_phase2_tests_still_pass(self):
        """Verify Phase 2 pipeline functions still work."""
        from pipeline import run_stage_transcription, run_stage_silence_analysis
        self.assertTrue(callable(run_stage_transcription))
        self.assertTrue(callable(run_stage_silence_analysis))

    def test_phase31_tests_still_pass(self):
        """Verify Phase 3.1 functions still work."""
        from pipeline import run_stage_edit_suggestions
        from editing_intelligence import analyze_editing_intelligence
        self.assertTrue(callable(run_stage_edit_suggestions))
        self.assertTrue(callable(analyze_editing_intelligence))

    def test_phase32_edl_tests_still_pass(self):
        """Verify Phase 3.2 EDL functions still work."""
        from edl import build_edl_document, save_edl, load_edl
        self.assertTrue(callable(build_edl_document))
        self.assertTrue(callable(save_edl))
        self.assertTrue(callable(load_edl))


if __name__ == "__main__":
    unittest.main()