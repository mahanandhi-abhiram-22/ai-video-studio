"""Automated tests for Phase 1 — Foundation of AI Video Studio.

Uses Python's built-in unittest (no external dependencies).
Creates temporary directories and dummy files for testing.
Does not touch any real video files.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from db import (
    init_db,
    create_job,
    job_exists,
    get_job,
    update_job_status,
    update_job_paths,
    list_jobs,
    get_db_path,
)
from ingest import (
    compute_file_hash,
    scan_input_dir,
    ingest_video,
    copy_to_processing,
    is_duplicate_by_hash,
    VIDEO_EXTENSIONS,
    is_video_file,
)
from metadata import (
    extract_metadata_file,
    FFmpegNotFoundError,
    check_ffmpeg_available,
    extract_metadata,
)
from pipeline import (
    load_settings,
    run_pipeline,
    run_all_pending,
    get_project_root,
    resolve_path,
    generate_job_id,
    _recover_failed_job,
)
from cli import setup_logging


def make_dummy_video(path: str, duration: int = 5) -> None:
    """Create a minimal valid MP4 file using FFmpeg for testing.

    If FFmpeg is not available, creates a dummy file with MP4-like bytes
    (will fail FFprobe but useful for testing error handling).
    """
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-f", "lavfi",
                "-i", f"testsrc=duration={duration}:size=320x240:rate=30",
                "-f", "lavfi",
                "-i", f"sine=frequency=440:duration={duration}",
                "-c:v", "libx264",
                "-c:a", "aac",
                "-shortest",
                path,
                "-y",
            ],
            capture_output=True,
            check=True,
            timeout=30,
        )
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        # Fallback: write dummy bytes that look like an MP4
        with open(path, "wb") as f:
            f.write(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00" + b"\x00" * 1000)


class Phase1TestCase(unittest.TestCase):
    """Base test case with temporary directories."""

    def setUp(self):
        """Create temporary directories for each test."""
        self.temp_dir = tempfile.mkdtemp(prefix="ai_video_test_")
        self.x_raw = os.path.join(self.temp_dir, "X_RAW")
        self.processing = os.path.join(self.temp_dir, "PROCESSING")
        self.config = os.path.join(self.temp_dir, "CONFIG")
        self.logs = os.path.join(self.temp_dir, "LOGS")
        self.y_final = os.path.join(self.temp_dir, "Y_FINAL")

        for d in [self.x_raw, self.processing, self.config, self.logs, self.y_final]:
            os.makedirs(d, exist_ok=True)

        self.db_path = os.path.join(self.config, "jobs.db")
        init_db(self.db_path)

    def tearDown(self):
        """Remove temporary directories after each test."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)


class TestDatabase(Phase1TestCase):
    """Tests for SQLite job tracking (db.py)."""

    def test_create_and_get_job(self):
        """A job can be created and retrieved from the database."""
        row_id = create_job(self.db_path, "test-job-1", "X_RAW/video.mp4", "abc123")
        self.assertIsNotNone(row_id)

        job = get_job(self.db_path, "test-job-1")
        self.assertIsNotNone(job)
        self.assertEqual(job["job_id"], "test-job-1")
        self.assertEqual(job["source_path"], "X_RAW/video.mp4")
        self.assertEqual(job["source_hash"], "abc123")
        self.assertEqual(job["status"], "pending")
        self.assertEqual(job["current_stage"], "ingest")

    def test_duplicate_prevention(self):
        """Creating a job with the same job_id raises ValueError."""
        create_job(self.db_path, "test-job-1", "X_RAW/video.mp4", "abc123")
        with self.assertRaises(ValueError):
            create_job(self.db_path, "test-job-1", "X_RAW/video.mp4", "abc123")

    def test_job_exists(self):
        """job_exists returns True for existing jobs, False otherwise."""
        self.assertFalse(job_exists(self.db_path, "nonexistent"))
        create_job(self.db_path, "test-job-1", "X_RAW/video.mp4", "abc123")
        self.assertTrue(job_exists(self.db_path, "test-job-1"))

    def test_update_job_status(self):
        """Job status and stage can be updated."""
        create_job(self.db_path, "test-job-1", "X_RAW/video.mp4", "abc123")
        update_job_status(self.db_path, "test-job-1", "running", current_stage="metadata")

        job = get_job(self.db_path, "test-job-1")
        self.assertEqual(job["status"], "running")
        self.assertEqual(job["current_stage"], "metadata")

    def test_update_job_status_preserves_error_message(self):
        """update_job_status should not erase an existing error message."""
        create_job(self.db_path, "test-job-1", "X_RAW/video.mp4", "abc123")
        update_job_status(
            self.db_path, "test-job-1", "failed",
            current_stage="metadata", error_message="Something went wrong"
        )

        # Update status again without providing error_message -> should preserve
        update_job_status(self.db_path, "test-job-1", "running", current_stage="ingest")
        job = get_job(self.db_path, "test-job-1")
        self.assertEqual(job["error_message"], "Something went wrong")

    def test_update_job_status_clear_error(self):
        """clear_error=True should intentionally clear the error message."""
        create_job(self.db_path, "test-job-1", "X_RAW/video.mp4", "abc123")
        update_job_status(
            self.db_path, "test-job-1", "failed",
            current_stage="metadata", error_message="Something went wrong"
        )

        # Now clear the error
        update_job_status(
            self.db_path, "test-job-1", "pending",
            current_stage="ingest", clear_error=True
        )
        job = get_job(self.db_path, "test-job-1")
        self.assertIsNone(job["error_message"])

    def test_update_job_paths(self):
        """Output file paths can be updated for a job."""
        create_job(self.db_path, "test-job-1", "X_RAW/video.mp4", "abc123")
        update_job_paths(
            self.db_path, "test-job-1",
            metadata_path="PROCESSING/job1/metadata.json",
            output_path="Y_FINAL/YouTube/video.mp4",
        )
        job = get_job(self.db_path, "test-job-1")
        self.assertEqual(job["metadata_path"], "PROCESSING/job1/metadata.json")
        self.assertEqual(job["output_path"], "Y_FINAL/YouTube/video.mp4")

    def test_list_jobs(self):
        """list_jobs returns all jobs ordered by creation time."""
        create_job(self.db_path, "job-1", "X_RAW/a.mp4", "hash1")
        create_job(self.db_path, "job-2", "X_RAW/b.mp4", "hash2")
        jobs = list_jobs(self.db_path)
        self.assertEqual(len(jobs), 2)


class TestIngestion(Phase1TestCase):
    """Tests for ingestion and duplicate detection (ingest.py)."""

    def test_compute_file_hash(self):
        """SHA-256 hash is deterministic and chunk-safe."""
        test_file = os.path.join(self.temp_dir, "test.bin")
        with open(test_file, "wb") as f:
            f.write(b"hello world" * 1000)

        h1 = compute_file_hash(test_file)
        h2 = compute_file_hash(test_file)
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)  # SHA-256 hex length

    def test_scan_input_dir(self):
        """scan_input_dir finds video files and ignores non-video files."""
        # Create video files
        with open(os.path.join(self.x_raw, "video1.mp4"), "wb") as f:
            f.write(b"dummy")
        with open(os.path.join(self.x_raw, "video2.mov"), "wb") as f:
            f.write(b"dummy")
        # Create non-video file
        with open(os.path.join(self.x_raw, "readme.txt"), "wb") as f:
            f.write(b"dummy")

        videos = scan_input_dir(self.x_raw)
        self.assertEqual(len(videos), 2)
        self.assertTrue(any("video1.mp4" in v for v in videos))
        self.assertTrue(any("video2.mov" in v for v in videos))

    def test_scan_input_dir_missing(self):
        """scan_input_dir returns empty list for missing directory."""
        videos = scan_input_dir(os.path.join(self.temp_dir, "NONEXISTENT"))
        self.assertEqual(videos, [])

    def test_is_video_file(self):
        """is_video_file recognizes supported extensions."""
        for ext in VIDEO_EXTENSIONS:
            self.assertTrue(is_video_file(f"test{ext}"))
        self.assertFalse(is_video_file("test.txt"))
        self.assertFalse(is_video_file("test.jpg"))

    def test_ingest_video_new(self):
        """Ingesting a new video creates a working copy and returns success."""
        source = os.path.join(self.x_raw, "test.mp4")
        with open(source, "wb") as f:
            f.write(b"dummy video content" * 100)

        result = ingest_video(source, self.processing, self.db_path)
        self.assertIsNone(result["error"])
        self.assertFalse(result["is_duplicate"])
        self.assertIsNotNone(result["working_copy"])
        self.assertTrue(os.path.exists(result["working_copy"]))

    def test_ingest_video_duplicate(self):
        """Ingesting the same video twice detects the duplicate."""
        source = os.path.join(self.x_raw, "test.mp4")
        with open(source, "wb") as f:
            f.write(b"dummy video content" * 100)

        # First ingest
        result1 = ingest_video(source, self.processing, self.db_path)
        self.assertFalse(result1["is_duplicate"])

        # Create job in DB (simulating pipeline creating it)
        create_job(self.db_path, result1["job_id"], result1["source_path"],
                   result1["source_hash"])

        # Second ingest should detect duplicate
        result2 = ingest_video(source, self.processing, self.db_path)
        self.assertTrue(result2["is_duplicate"])
        self.assertEqual(result2["existing_job_id"], result1["job_id"])

    def test_ingest_preserves_original(self):
        """Original file in X_RAW is never modified."""
        source = os.path.join(self.x_raw, "test.mp4")
        content = b"dummy video content" * 100
        with open(source, "wb") as f:
            f.write(content)
        original_hash = hashlib.sha256(content).hexdigest()

        ingest_video(source, self.processing, self.db_path)

        with open(source, "rb") as f:
            current_hash = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(original_hash, current_hash)

    def test_copy_to_processing_atomic(self):
        """copy_to_processing uses atomic copy (temp file + rename)."""
        source = os.path.join(self.x_raw, "test.mp4")
        with open(source, "wb") as f:
            f.write(b"dummy video content" * 100)

        dest = copy_to_processing(source, self.processing, "test-job")
        self.assertTrue(os.path.exists(dest))

        # No temp files should remain
        job_dir = os.path.join(self.processing, "test-job")
        temp_files = [f for f in os.listdir(job_dir) if f.startswith(".tmp_copy_")]
        self.assertEqual(len(temp_files), 0)

    def test_copy_to_processing_verifies_existing_copy(self):
        """If a working copy exists with wrong hash, it is re-copied."""
        source = os.path.join(self.x_raw, "test.mp4")
        with open(source, "wb") as f:
            f.write(b"original content")

        # First copy
        dest = copy_to_processing(source, self.processing, "test-job")
        self.assertTrue(os.path.exists(dest))

        # Corrupt the working copy
        with open(dest, "wb") as f:
            f.write(b"corrupted")

        # Re-copy should detect mismatch and fix it
        dest2 = copy_to_processing(source, self.processing, "test-job")
        with open(dest2, "rb") as f:
            content = f.read()
        self.assertEqual(content, b"original content")

    def test_copy_to_processing_skips_valid_existing_copy(self):
        """If a working copy exists with matching hash, it is reused."""
        source = os.path.join(self.x_raw, "test.mp4")
        with open(source, "wb") as f:
            f.write(b"original content")

        # First copy
        dest1 = copy_to_processing(source, self.processing, "test-job")

        # Second copy should reuse existing (no error, same path)
        dest2 = copy_to_processing(source, self.processing, "test-job")
        self.assertEqual(dest1, dest2)

    def test_is_duplicate_by_hash(self):
        """is_duplicate_by_hash finds existing jobs by source hash."""
        create_job(self.db_path, "job-1", "X_RAW/video.mp4", "hash123")
        result = is_duplicate_by_hash(self.db_path, "hash123")
        self.assertEqual(result, "job-1")

        result2 = is_duplicate_by_hash(self.db_path, "nonexistent")
        self.assertIsNone(result2)


class TestMetadata(Phase1TestCase):
    """Tests for metadata extraction (metadata.py)."""

    def test_ffmpeg_available(self):
        """FFmpeg and FFprobe are available on this system."""
        try:
            check_ffmpeg_available()
        except FFmpegNotFoundError:
            self.skipTest("FFmpeg not installed on this system")

    def test_extract_metadata_real_video(self):
        """Metadata extraction works on a real FFmpeg-generated video."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path)

        metadata_path = os.path.join(self.processing, "metadata.json")
        metadata = extract_metadata_file(video_path, "ffprobe", metadata_path)

        self.assertIsNotNone(metadata["duration"])
        self.assertGreater(metadata["duration"], 0)
        self.assertIsNotNone(metadata["width"])
        self.assertIsNotNone(metadata["height"])
        self.assertIsNotNone(metadata["video_codec"])
        self.assertTrue(os.path.exists(metadata_path))

    def test_extract_metadata_corrupted_file(self):
        """Corrupted video file raises RuntimeError, not a crash."""
        corrupted = os.path.join(self.x_raw, "corrupted.mp4")
        with open(corrupted, "wb") as f:
            f.write(b"this is not a video file at all" * 100)

        with self.assertRaises(RuntimeError):
            extract_metadata_file(corrupted, "ffprobe")

    def test_extract_metadata_ffprobe_not_found(self):
        """Missing FFprobe raises FFmpegNotFoundError with clear message."""
        with self.assertRaises(FFmpegNotFoundError):
            check_ffmpeg_available(ffprobe_exe="ffprobe_nonexistent_xyz")

    def test_extract_metadata_missing_streams(self):
        """extract_metadata handles FFprobe data with missing streams."""
        # FFprobe data with no streams at all
        ffprobe_data = {"format": {"duration": "10.0", "size": "1000", "format_name": "mp4"}}
        metadata = extract_metadata(ffprobe_data)
        self.assertIsNone(metadata["width"])
        self.assertIsNone(metadata["height"])
        self.assertIsNone(metadata["video_codec"])
        self.assertIsNone(metadata["audio_codec"])
        self.assertEqual(metadata["duration"], 10.0)

    def test_parse_fps(self):
        """FPS parsing handles various frame rate formats."""
        from metadata import _parse_fps
        self.assertEqual(_parse_fps("30/1"), 30.0)
        self.assertAlmostEqual(_parse_fps("60000/1001"), 59.94, places=1)
        self.assertIsNone(_parse_fps("0/0"))
        self.assertIsNone(_parse_fps(None))
        self.assertIsNone(_parse_fps("invalid"))


class TestPipeline(Phase1TestCase):
    """Tests for pipeline orchestration (pipeline.py)."""

    def test_run_pipeline_new_video(self):
        """Pipeline processes a new video through metadata stage."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path)

        settings = {
            "paths": {
                "input_dir": self.x_raw,
                "processing_dir": self.processing,
                "output_dir": self.y_final,
                "logs_dir": self.logs,
                "config_dir": self.config,
                "db_path": self.db_path,
            },
            "ffmpeg": {
                "ffmpeg_exe": "ffmpeg",
                "ffprobe_exe": "ffprobe",
            },
        }

        result = run_pipeline(video_path, settings, self.db_path)
        self.assertIsNone(result.get("error"))
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["current_stage"], "analysis_report")
        self.assertIsNotNone(result["metadata_path"])
        self.assertTrue(os.path.exists(result["metadata_path"]))

    def test_run_pipeline_completed_job_not_reprocessed(self):
        """A completed job is skipped on re-run."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path)

        settings = {
            "paths": {
                "input_dir": self.x_raw,
                "processing_dir": self.processing,
                "output_dir": self.y_final,
                "logs_dir": self.logs,
                "config_dir": self.config,
                "db_path": self.db_path,
            },
            "ffmpeg": {
                "ffmpeg_exe": "ffmpeg",
                "ffprobe_exe": "ffprobe",
            },
        }

        # First run
        result1 = run_pipeline(video_path, settings, self.db_path)
        self.assertEqual(result1["status"], "completed")

        # Second run should skip
        result2 = run_pipeline(video_path, settings, self.db_path)
        self.assertEqual(result2["status"], "completed")
        self.assertEqual(result2["current_stage"], "analysis_report")

    def test_failed_job_recovery(self):
        """A failed job can be recovered and re-processed."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path)

        settings = {
            "paths": {
                "input_dir": self.x_raw,
                "processing_dir": self.processing,
                "output_dir": self.y_final,
                "logs_dir": self.logs,
                "config_dir": self.config,
                "db_path": self.db_path,
            },
            "ffmpeg": {
                "ffmpeg_exe": "ffmpeg",
                "ffprobe_exe": "ffprobe",
            },
        }

        # First run succeeds
        result1 = run_pipeline(video_path, settings, self.db_path)
        self.assertEqual(result1["status"], "completed")

        # Manually mark the job as failed
        update_job_status(
            self.db_path, result1["job_id"], "failed",
            current_stage="metadata", error_message="Simulated failure"
        )

        # Verify it's failed
        job = get_job(self.db_path, result1["job_id"])
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["error_message"], "Simulated failure")

        # Re-run pipeline - should recover the failed job
        result2 = run_pipeline(video_path, settings, self.db_path)
        # The job should be recovered and re-processed
        # (It may succeed or fail, but shouldn't crash with IntegrityError)
        self.assertIsNotNone(result2["job_id"])

        # Verify error message was cleared
        job2 = get_job(self.db_path, result1["job_id"])
        self.assertIsNone(job2["error_message"])

    def test_pipeline_continues_after_one_failure(self):
        """If one video fails, the pipeline continues with the next."""
        # Create a valid video
        valid_video = os.path.join(self.x_raw, "valid.mp4")
        make_dummy_video(valid_video)

        # Create a corrupted video
        corrupted_video = os.path.join(self.x_raw, "corrupted.mp4")
        with open(corrupted_video, "wb") as f:
            f.write(b"not a video" * 100)

        settings = {
            "paths": {
                "input_dir": self.x_raw,
                "processing_dir": self.processing,
                "output_dir": self.y_final,
                "logs_dir": self.logs,
                "config_dir": self.config,
                "db_path": self.db_path,
            },
            "ffmpeg": {
                "ffmpeg_exe": "ffmpeg",
                "ffprobe_exe": "ffprobe",
            },
        }

        results = run_all_pending(settings, self.db_path)

        # Should have results for both videos
        self.assertEqual(len(results), 2)

        # At least one should succeed (the valid one)
        succeeded = [r for r in results if r.get("status") == "completed"]
        self.assertGreaterEqual(len(succeeded), 1, "Valid video should succeed")

        # The corrupted one should be marked as failed
        failed = [r for r in results if r.get("status") == "failed" or r.get("error")]
        self.assertGreaterEqual(len(failed), 1, "Corrupted video should fail")

    def test_original_file_unchanged_after_pipeline(self):
        """Original file in X_RAW is not modified by the pipeline."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path)

        with open(video_path, "rb") as f:
            original_hash = hashlib.sha256(f.read()).hexdigest()

        settings = {
            "paths": {
                "input_dir": self.x_raw,
                "processing_dir": self.processing,
                "output_dir": self.y_final,
                "logs_dir": self.logs,
                "config_dir": self.config,
                "db_path": self.db_path,
            },
            "ffmpeg": {
                "ffmpeg_exe": "ffmpeg",
                "ffprobe_exe": "ffprobe",
            },
        }

        run_pipeline(video_path, settings, self.db_path)

        with open(video_path, "rb") as f:
            current_hash = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(original_hash, current_hash)


class TestPaths(unittest.TestCase):
    """Tests for path resolution (Priority 4)."""

    def test_get_project_root(self):
        """get_project_root returns the project root directory."""
        root = get_project_root()
        self.assertTrue(root.exists())
        self.assertTrue((root / "main.py").exists())
        self.assertTrue((root / "src").exists())

    def test_resolve_path_absolute(self):
        """resolve_path returns absolute paths unchanged."""
        # On Windows, absolute paths start with a drive letter
        absolute = "C:\\foo\\bar\\baz"
        self.assertEqual(resolve_path(absolute), absolute)

    def test_resolve_path_relative(self):
        """resolve_path joins relative paths with project root."""
        root = get_project_root()
        resolved = resolve_path("CONFIG/settings.yaml")
        self.assertEqual(resolved, str(root / "CONFIG" / "settings.yaml"))

    def test_load_settings_resolves_paths(self):
        """load_settings resolves all path values to absolute paths."""
        settings = load_settings(config_dir="CONFIG")
        for key, value in settings["paths"].items():
            if isinstance(value, str):
                self.assertTrue(os.path.isabs(value),
                                f"Path {key}={value} is not absolute")


class TestLogging(unittest.TestCase):
    """Tests for persistent logging (Priority 5)."""

    def test_setup_logging_creates_log_file(self):
        """setup_logging creates LOGS directory and pipeline.log."""
        temp_dir = tempfile.mkdtemp(prefix="ai_video_log_test_")
        try:
            logs_dir = os.path.join(temp_dir, "LOGS")
            setup_logging(logs_dir)
            self.assertTrue(os.path.exists(logs_dir))
            log_file = os.path.join(logs_dir, "pipeline.log")
            self.assertTrue(os.path.exists(log_file))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()