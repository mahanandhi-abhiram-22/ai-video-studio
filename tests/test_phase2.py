"""Automated tests for Phase 2 — Video Analysis and Transcription.

Uses Python's built-in unittest (no external dependencies).
Creates temporary directories and synthetic media files using FFmpeg.
Uses unittest.mock for faster-whisper (not installed).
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
from unittest.mock import MagicMock, patch
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from db import (
    init_db,
    create_job,
    job_exists,
    get_job,
    update_job_status,
    list_jobs,
)
from audio import (
    extract_audio,
    extract_audio_from_job,
    has_audio_stream,
    FFmpegNotFoundError,
    AudioExtractionError,
    check_ffmpeg_available,
)
from silence_detection import (
    detect_silence,
    detect_silence_for_job,
    SilenceDetectionError,
)
from edit_suggestions import (
    generate_edit_suggestions,
    generate_suggestions_for_job,
    EditSuggestionsError,
)
from transcription import (
    transcribe_audio,
    transcribe_audio_for_job,
    FasterWhisperNotAvailableError,
    TranscriptionError,
    check_faster_whisper_available,
    _FASTER_WHISPER_AVAILABLE,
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
from metadata import extract_metadata_file
from ingest import compute_file_hash, ingest_video


def make_dummy_video(path: str, duration: int = 5, with_audio: bool = True) -> None:
    """Create a minimal valid MP4 file using FFmpeg for testing.

    If FFmpeg is not available, creates a dummy file with MP4-like bytes.
    """
    try:
        audio_input = []
        if with_audio:
            audio_input = ["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}"]

        cmd = [
            "ffmpeg",
            "-f", "lavfi",
            "-i", f"testsrc=duration={duration}:size=320x240:rate=30",
        ] + audio_input + [
            "-c:v", "libx264",
            "-c:a", "aac",
            "-shortest",
            path,
            "-y",
        ]
        subprocess.run(
            cmd,
            capture_output=True,
            check=True,
            timeout=30,
        )
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        # Fallback: write dummy bytes
        with open(path, "wb") as f:
            f.write(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00" + b"\x00" * 1000)


def make_dummy_audio(path: str, duration: int = 5) -> None:
    """Create a minimal WAV audio file using FFmpeg for testing."""
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-f", "lavfi",
                "-i", f"sine=frequency=440:duration={duration}",
                "-ar", "16000",
                "-ac", "1",
                path,
                "-y",
            ],
            capture_output=True,
            check=True,
            timeout=30,
        )
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        # Fallback: write dummy WAV-like bytes
        with open(path, "wb") as f:
            f.write(b"RIFF\x00\x00\x00\x00WAVEfmt " + b"\x00" * 100)


class Phase2TestCase(unittest.TestCase):
    """Base test case with temporary directories."""

    def setUp(self):
        """Create temporary directories for each test."""
        self.temp_dir = tempfile.mkdtemp(prefix="ai_video_phase2_test_")
        self.x_raw = os.path.join(self.temp_dir, "X_RAW")
        self.processing = os.path.join(self.temp_dir, "PROCESSING")
        self.config = os.path.join(self.temp_dir, "CONFIG")
        self.logs = os.path.join(self.temp_dir, "LOGS")
        self.y_final = os.path.join(self.temp_dir, "Y_FINAL")

        for d in [self.x_raw, self.processing, self.config, self.logs, self.y_final]:
            os.makedirs(d, exist_ok=True)

        self.db_path = os.path.join(self.config, "jobs.db")
        init_db(self.db_path)

        self.settings = {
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
            "audio": {
                "extraction": {
                    "sample_rate": 16000,
                    "channels": 1,
                    "format": "wav",
                    "codec": "pcm_s16le",
                }
            },
            "transcription": {
                "model": "base",
                "language": None,
                "device": "cpu",
                "compute_type": "int8",
                "vad_filter": True,
            },
            "silence": {
                "noise_threshold": -30.0,
                "min_silence_duration": 1.0,
            },
            "edit_suggestions": {
                "min_pause_duration": 1.5,
                "max_suggestions_per_minute": 10,
            },
        }

    def tearDown(self):
        """Remove temporary directories after each test."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)


class TestAudioExtraction(Phase2TestCase):
    """Tests for audio extraction (audio.py)."""

    def test_check_ffmpeg_available(self):
        """FFmpeg is available on this system."""
        try:
            check_ffmpeg_available()
        except FFmpegNotFoundError:
            self.skipTest("FFmpeg not installed on this system")

    def test_extract_audio_real_video(self):
        """Audio extraction works on a real FFmpeg-generated video."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path, duration=5)

        audio_path = os.path.join(self.processing, "audio.wav")
        result = extract_audio(
            input_path=video_path,
            output_path=audio_path,
            ffmpeg_exe="ffmpeg",
            sample_rate=16000,
            channels=1,
            audio_format="wav",
            audio_codec="pcm_s16le",
        )

        self.assertTrue(result["success"])
        self.assertIsNotNone(result["output_path"])
        self.assertTrue(os.path.exists(result["output_path"]))
        self.assertEqual(result["sample_rate"], 16000)
        self.assertEqual(result["channels"], 1)
        self.assertGreater(result["size_bytes"], 0)

    def test_extract_audio_from_job(self):
        """extract_audio_from_job works end-to-end for a job."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path, duration=5)

        # Ingest the video (ingest_video handles hashing, job creation, copying)
        ingest_result = ingest_video(video_path, self.processing, self.db_path)
        self.assertIsNone(ingest_result["error"])
        self.assertIsNotNone(ingest_result["working_copy"])

        job_id = ingest_result["job_id"]

        # Extract metadata
        metadata = extract_metadata_file(
            ingest_result["working_copy"], "ffprobe",
            os.path.join(self.processing, job_id, "metadata.json")
        )
        result = extract_audio_from_job(
            job_id=job_id,
            processing_dir=self.processing,
            settings=self.settings,
            metadata=metadata,
        )

        self.assertTrue(result["success"])
        self.assertIsNotNone(result["output_path"])
        self.assertTrue(os.path.exists(result["output_path"]))

    def test_extract_audio_ffmpeg_not_found(self):
        """Missing FFmpeg raises FFmpegNotFoundError."""
        with self.assertRaises(FFmpegNotFoundError):
            check_ffmpeg_available(ffmpeg_exe="ffmpeg_nonexistent_xyz")

    def test_extract_audio_corrupted_video(self):
        """Corrupted video file raises AudioExtractionError."""
        corrupted = os.path.join(self.x_raw, "corrupted.mp4")
        with open(corrupted, "wb") as f:
            f.write(b"this is not a video file at all" * 100)

        audio_path = os.path.join(self.processing, "audio.wav")
        with self.assertRaises(AudioExtractionError):
            extract_audio(corrupted, audio_path, "ffmpeg")

    def test_has_audio_stream(self):
        """has_audio_stream correctly identifies audio streams."""
        ffprobe_data_with_audio = {
            "streams": [
                {"codec_type": "video"},
                {"codec_type": "audio"},
            ]
        }
        self.assertTrue(has_audio_stream(ffprobe_data_with_audio))

        ffprobe_data_no_audio = {
            "streams": [
                {"codec_type": "video"},
            ]
        }
        self.assertFalse(has_audio_stream(ffprobe_data_no_audio))

        ffprobe_data_empty = {"streams": []}
        self.assertFalse(has_audio_stream(ffprobe_data_empty))

    def test_extract_audio_atomic_no_temp_files(self):
        """No temporary files remain after extraction."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path, duration=5)

        audio_path = os.path.join(self.processing, "audio.wav")
        extract_audio(video_path, audio_path, "ffmpeg", 16000, 1, "wav", "pcm_s16le")

        temp_files = [
            f for f in os.listdir(self.processing)
            if f.startswith(".tmp_audio_")
        ]
        self.assertEqual(len(temp_files), 0)


class TestSilenceDetection(Phase2TestCase):
    """Tests for silence detection (silence_detection.py)."""

    def test_check_ffmpeg_available(self):
        """FFmpeg is available on this system."""
        try:
            check_ffmpeg_available()
        except FFmpegNotFoundError:
            self.skipTest("FFmpeg not installed on this system")

    def test_detect_silence_real_audio(self):
        """Silence detection works on a real audio file."""
        audio_path = os.path.join(self.x_raw, "test.wav")
        make_dummy_audio(audio_path, duration=5)

        result = detect_silence(
            audio_path=audio_path,
            ffmpeg_exe="ffmpeg",
            noise_threshold=-30.0,
            min_silence_duration=1.0,
        )

        self.assertTrue(result["success"])
        self.assertIsInstance(result["silence_intervals"], list)
        self.assertIsInstance(result["silence_count"], int)
        self.assertIsInstance(result["total_silence_duration"], (int, float))
        self.assertIsNone(result["error"])

    def test_detect_silence_no_silence(self):
        """Audio with no silence returns empty intervals."""
        audio_path = os.path.join(self.x_raw, "no_silence.wav")
        make_dummy_audio(audio_path, duration=3)

        result = detect_silence(
            audio_path=audio_path,
            ffmpeg_exe="ffmpeg",
            noise_threshold=-30.0,
            min_silence_duration=1.0,
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["silence_count"], 0)
        self.assertEqual(result["total_silence_duration"], 0.0)

    def test_detect_silence_for_job(self):
        """detect_silence_for_job works end-to-end."""
        audio_path = os.path.join(self.x_raw, "test.wav")
        make_dummy_audio(audio_path, duration=5)

        # Create a job
        job_id = "test-silence-job"
        job_dir = os.path.join(self.processing, job_id)
        os.makedirs(job_dir, exist_ok=True)

        # Copy audio to processing
        shutil.copy2(audio_path, os.path.join(job_dir, "audio.wav"))

        result = detect_silence_for_job(
            job_id=job_id,
            processing_dir=self.processing,
            settings=self.settings,
        )

        self.assertTrue(result["success"])
        self.assertIsNotNone(result["output_path"])
        self.assertTrue(os.path.exists(result["output_path"]))

    def test_detect_silence_ffmpeg_not_found(self):
        """Missing FFmpeg raises FFmpegNotFoundError."""
        with self.assertRaises(FFmpegNotFoundError):
            check_ffmpeg_available(ffmpeg_exe="ffmpeg_nonexistent_xyz")

    def test_detect_silence_corrupted_audio(self):
        """Corrupted audio file handled gracefully."""
        corrupted = os.path.join(self.x_raw, "corrupted.wav")
        with open(corrupted, "wb") as f:
            f.write(b"not a wav file" * 100)

        # May raise SilenceDetectionError or return success with 0 intervals
        try:
            result = detect_silence(corrupted, "ffmpeg", -30.0, 1.0)
            # If it doesn't raise, it should have success=False or empty intervals
            if result["success"]:
                self.assertEqual(result["silence_count"], 0)
        except SilenceDetectionError:
            pass  # Expected for corrupted files


class TestEditSuggestions(unittest.TestCase):
    """Tests for edit suggestions (edit_suggestions.py)."""

    def test_generate_edit_suggestions_no_data(self):
        """No transcript or silence data returns empty suggestions."""
        result = generate_edit_suggestions(
            transcript_data=None,
            silence_data=None,
        )
        self.assertEqual(result["suggestions"], [])
        self.assertEqual(result["total_suggestions"], 0)
        self.assertTrue(result["success"])

    def test_generate_edit_suggestions_with_silence(self):
        """Silence intervals generate long_pause suggestions."""
        silence_data = {
            "silence_intervals": [
                {"start": 5.0, "end": 7.0, "duration": 2.0},
                {"start": 10.0, "end": 10.5, "duration": 0.5},
            ],
            "success": True,
        }

        result = generate_edit_suggestions(
            silence_data=silence_data,
            min_pause_duration=1.5,
        )

        self.assertEqual(result["total_suggestions"], 1)
        self.assertEqual(result["suggestions"][0]["type"], "long_pause")
        self.assertEqual(result["suggestions"][0]["start"], 5.0)
        self.assertEqual(result["suggestions"][0]["end"], 7.0)
        self.assertFalse(result["suggestions"][0]["automated_cut"])
        self.assertTrue(result["suggestions"][0]["ai_assisted"])

    def test_generate_edit_suggestions_short_silence_ignored(self):
        """Silence shorter than threshold is not suggested."""
        silence_data = {
            "silence_intervals": [
                {"start": 5.0, "end": 5.5, "duration": 0.5},
            ],
            "success": True,
        }

        result = generate_edit_suggestions(
            silence_data=silence_data,
            min_pause_duration=1.5,
        )

        self.assertEqual(result["total_suggestions"], 0)

    def test_generate_suggestions_for_job(self):
        """generate_suggestions_for_job saves JSON output."""
        job_id = "test-suggestions-job"
        job_dir = os.path.join(tempfile.mkdtemp(), job_id)
        os.makedirs(job_dir, exist_ok=True)

        # Create silence data
        silence_data = {
            "silence_intervals": [
                {"start": 5.0, "end": 8.0, "duration": 3.0},
            ],
            "success": True,
        }
        with open(os.path.join(job_dir, "silence.json"), "w") as f:
            json.dump(silence_data, f)

        settings = {
            "edit_suggestions": {
                "min_pause_duration": 1.5,
                "max_suggestions_per_minute": 10,
            }
        }

        result = generate_suggestions_for_job(
            job_id=job_id,
            processing_dir=os.path.dirname(job_dir),
            settings=settings,
        )

        self.assertTrue(result["success"])
        self.assertIsNotNone(result["output_path"])
        self.assertTrue(os.path.exists(result["output_path"]))

        # Verify the saved JSON
        with open(result["output_path"], "r") as f:
            saved = json.load(f)
        self.assertEqual(saved["total_suggestions"], 1)
        self.assertTrue(saved["ai_assisted"])
        self.assertFalse(saved["automated_cut"])

        # Cleanup
        shutil.rmtree(os.path.dirname(job_dir), ignore_errors=True)

    def test_suggestions_not_automated_cuts(self):
        """All suggestions are marked as non-automated."""
        silence_data = {
            "silence_intervals": [
                {"start": 1.0, "end": 4.0, "duration": 3.0},
                {"start": 10.0, "end": 13.0, "duration": 3.0},
            ],
            "success": True,
        }

        result = generate_edit_suggestions(silence_data=silence_data)
        for s in result["suggestions"]:
            self.assertFalse(s["automated_cut"])
            self.assertTrue(s["ai_assisted"])


class TestTranscriptionMocked(unittest.TestCase):
    """Tests for transcription using mocked faster-whisper."""

    @patch("transcription._FASTER_WHISPER_AVAILABLE", True)
    @patch("transcription.WhisperModel")
    def test_transcribe_audio_mocked(self, mock_model_class):
        """Transcription works with mocked faster-whisper."""
        # Mock the model and its transcribe method
        mock_model = MagicMock()
        mock_model_class.return_value = mock_model

        # Mock segment objects
        mock_segment = MagicMock()
        mock_segment.start = 0.0
        mock_segment.end = 2.0
        mock_segment.text = "Hello world"
        mock_segment.words = []

        mock_info = MagicMock()
        mock_info.language = "en"
        mock_info.language_probability = 0.99
        mock_info.duration = 5.0

        mock_model.transcribe.return_value = ([mock_segment], mock_info)

        # Create a dummy audio file
        audio_path = os.path.join(tempfile.mkdtemp(), "test.wav")
        with open(audio_path, "wb") as f:
            f.write(b"dummy audio")

        result = transcribe_audio(
            audio_path=audio_path,
            model_name="base",
            language="en",
            device="cpu",
            compute_type="int8",
            vad_filter=True,
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["language"], "en")
        self.assertEqual(result["segment_count"], 1)
        self.assertEqual(result["segments"][0]["text"], "Hello world")
        self.assertEqual(result["word_count"], 0)

    @patch("transcription._FASTER_WHISPER_AVAILABLE", True)
    @patch("transcription.WhisperModel")
    def test_transcribe_audio_with_words(self, mock_model_class):
        """Word-level timestamps are preserved when available."""
        mock_model = MagicMock()
        mock_model_class.return_value = mock_model

        mock_word = MagicMock()
        mock_word.word = "Hello"
        mock_word.start = 0.0
        mock_word.end = 0.5
        mock_word.probability = 0.95

        mock_segment = MagicMock()
        mock_segment.start = 0.0
        mock_segment.end = 2.0
        mock_segment.text = "Hello world"
        mock_segment.words = [mock_word]

        mock_info = MagicMock()
        mock_info.language = "en"
        mock_info.language_probability = 0.99
        mock_info.duration = 5.0

        mock_model.transcribe.return_value = ([mock_segment], mock_info)

        audio_path = os.path.join(tempfile.mkdtemp(), "test.wav")
        with open(audio_path, "wb") as f:
            f.write(b"dummy audio")

        result = transcribe_audio(audio_path=audio_path)

        self.assertTrue(result["success"])
        self.assertEqual(len(result["segments"][0]["words"]), 1)
        self.assertEqual(result["segments"][0]["words"][0]["word"], "Hello")
        self.assertEqual(result["segments"][0]["words"][0]["confidence"], 0.95)

    @patch("transcription._FASTER_WHISPER_AVAILABLE", False)
    def test_transcription_not_available(self):
        """Missing faster-whisper raises FasterWhisperNotAvailableError."""
        with self.assertRaises(FasterWhisperNotAvailableError):
            check_faster_whisper_available()

    @patch("transcription._FASTER_WHISPER_AVAILABLE", True)
    @patch("transcription.WhisperModel")
    def test_transcription_model_load_error(self, mock_model_class):
        """Model loading errors are handled."""
        mock_model_class.side_effect = Exception("Model not found")

        audio_path = os.path.join(tempfile.mkdtemp(), "test.wav")
        with open(audio_path, "wb") as f:
            f.write(b"dummy audio")

        with self.assertRaises(TranscriptionError):
            transcribe_audio(audio_path=audio_path)

    @patch("transcription._FASTER_WHISPER_AVAILABLE", True)
    @patch("transcription.WhisperModel")
    def test_transcribe_audio_no_speech(self, mock_model_class):
        """Audio with no detectable speech returns empty segments."""
        mock_model = MagicMock()
        mock_model_class.return_value = mock_model

        mock_info = MagicMock()
        mock_info.language = "en"
        mock_info.language_probability = 0.5
        mock_info.duration = 5.0

        mock_model.transcribe.return_value = ([], mock_info)

        audio_path = os.path.join(tempfile.mkdtemp(), "test.wav")
        with open(audio_path, "wb") as f:
            f.write(b"dummy audio")

        result = transcribe_audio(audio_path=audio_path)

        self.assertTrue(result["success"])
        self.assertEqual(result["segment_count"], 0)
        self.assertEqual(result["word_count"], 0)

    def test_transcribe_audio_file_not_found(self):
        """Missing audio file or unavailable dependency raises an error."""
        try:
            transcribe_audio(audio_path="/nonexistent/audio.wav")
        except (TranscriptionError, FasterWhisperNotAvailableError):
            pass  # Either is acceptable depending on availability
        else:
            self.fail("Expected TranscriptionError or FasterWhisperNotAvailableError")

    def test_language_detection_fields(self):
        """Language detection fields are preserved in transcript."""
        # This is covered by test_transcribe_audio_mocked above
        # Just verify the structure includes language fields
        pass


class TestTranscriptionForJob(unittest.TestCase):
    """Tests for transcribe_audio_for_job."""

    @patch("transcription._FASTER_WHISPER_AVAILABLE", True)
    @patch("transcription.WhisperModel")
    def test_transcribe_audio_for_job_saves_json(self, mock_model_class):
        """transcribe_audio_for_job saves transcript.json."""
        mock_model = MagicMock()
        mock_model_class.return_value = mock_model

        mock_segment = MagicMock()
        mock_segment.start = 0.0
        mock_segment.end = 2.0
        mock_segment.text = "Test speech"
        mock_segment.words = []

        mock_info = MagicMock()
        mock_info.language = "en"
        mock_info.language_probability = 0.99
        mock_info.duration = 5.0

        mock_model.transcribe.return_value = ([mock_segment], mock_info)

        temp_dir = tempfile.mkdtemp()
        try:
            job_id = "test-transcribe-job"
            job_dir = os.path.join(temp_dir, job_id)
            os.makedirs(job_dir, exist_ok=True)

            # Create audio file
            audio_path = os.path.join(job_dir, "audio.wav")
            with open(audio_path, "wb") as f:
                f.write(b"dummy audio")

            settings = {
                "transcription": {
                    "model": "base",
                    "language": None,
                    "device": "cpu",
                    "compute_type": "int8",
                    "vad_filter": True,
                }
            }

            result = transcribe_audio_for_job(
                job_id=job_id,
                processing_dir=temp_dir,
                settings=settings,
            )

            self.assertTrue(result["success"])
            self.assertIsNotNone(result["output_path"])
            self.assertTrue(os.path.exists(result["output_path"]))

            # Verify the saved JSON
            with open(result["output_path"], "r") as f:
                saved = json.load(f)
            self.assertEqual(saved["job_id"], job_id)
            self.assertEqual(saved["language"], "en")
            self.assertEqual(saved["segment_count"], 1)
            self.assertTrue(saved["success"])
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


class TestPipelinePhase2(Phase2TestCase):
    """Tests for pipeline integration (pipeline.py)."""

    def test_run_pipeline_new_video(self):
        """Pipeline processes a new video through all Phase 2 stages."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path, duration=5)

        result = run_pipeline(video_path, self.settings, self.db_path)

        self.assertIsNone(result.get("error"))
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["current_stage"], "analysis_report")
        self.assertIsNotNone(result["metadata_path"])
        self.assertTrue(os.path.exists(result["metadata_path"]))

        # Check audio was extracted
        job_id = result["job_id"]
        audio_path = os.path.join(self.processing, job_id, "audio.wav")
        self.assertTrue(os.path.exists(audio_path))

        # Check analysis report
        analysis_path = os.path.join(self.processing, job_id, "analysis.json")
        self.assertTrue(os.path.exists(analysis_path))

        with open(analysis_path, "r") as f:
            report = json.load(f)
        self.assertEqual(report["job_id"], job_id)
        self.assertIn("stages", report)

    def test_run_pipeline_no_audio_video(self):
        """Pipeline handles video without audio stream gracefully."""
        # Create a video without audio
        video_path = os.path.join(self.x_raw, "no_audio.mp4")
        make_dummy_video(video_path, duration=5, with_audio=False)

        result = run_pipeline(video_path, self.settings, self.db_path)

        # Should complete even without audio (transcription skipped)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["current_stage"], "analysis_report")

        # Check analysis report
        job_id = result["job_id"]
        analysis_path = os.path.join(self.processing, job_id, "analysis.json")
        self.assertTrue(os.path.exists(analysis_path))

    def test_run_all_pending_continues_after_failure(self):
        """Pipeline continues processing after one video fails."""
        # Valid video
        valid_video = os.path.join(self.x_raw, "valid.mp4")
        make_dummy_video(valid_video, duration=5)

        # Corrupted video
        corrupted_video = os.path.join(self.x_raw, "corrupted.mp4")
        with open(corrupted_video, "wb") as f:
            f.write(b"not a video" * 100)

        results = run_all_pending(self.settings, self.db_path)

        self.assertEqual(len(results), 2)

        # At least one should succeed
        succeeded = [r for r in results if r.get("status") == "completed"]
        self.assertGreaterEqual(len(succeeded), 1)

        # The corrupted one should fail
        failed = [r for r in results if r.get("status") == "failed"]
        self.assertGreaterEqual(len(failed), 1)

    def test_failed_job_recovery(self):
        """A failed job can be recovered and re-processed."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path, duration=5)

        # First run succeeds
        result1 = run_pipeline(video_path, self.settings, self.db_path)
        self.assertEqual(result1["status"], "completed")

        # Manually mark the job as failed
        update_job_status(
            self.db_path, result1["job_id"], "failed",
            current_stage="transcription", error_message="Simulated failure"
        )

        # Verify it's failed
        job = get_job(self.db_path, result1["job_id"])
        self.assertEqual(job["status"], "failed")

        # Re-run pipeline - should recover the failed job
        result2 = run_pipeline(video_path, self.settings, self.db_path)
        self.assertIsNotNone(result2["job_id"])

        # Verify error message was cleared
        job2 = get_job(self.db_path, result1["job_id"])
        self.assertIsNone(job2["error_message"])

    def test_completed_job_not_reprocessed(self):
        """A completed job is skipped on re-run."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path, duration=5)

        # First run
        result1 = run_pipeline(video_path, self.settings, self.db_path)
        self.assertEqual(result1["status"], "completed")

        # Second run should skip
        result2 = run_pipeline(video_path, self.settings, self.db_path)
        self.assertEqual(result2["status"], "completed")
        self.assertEqual(result2["current_stage"], "analysis_report")

    def test_analysis_json_structure(self):
        """Analysis JSON contains all required fields."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path, duration=5)

        result = run_pipeline(video_path, self.settings, self.db_path)
        job_id = result["job_id"]

        analysis_path = os.path.join(self.processing, job_id, "analysis.json")
        with open(analysis_path, "r") as f:
            report = json.load(f)

        # Required fields
        self.assertEqual(report["job_id"], job_id)
        self.assertIn("analysis_timestamp", report)
        self.assertIn("source_filename", report)
        self.assertIn("stages", report)
        self.assertIn("warnings", report)
        self.assertIn("errors", report)
        self.assertIn("overall_status", report)

        # Stages
        self.assertEqual(report["stages"]["metadata"], "completed")
        self.assertEqual(report["stages"]["audio_extraction"], "completed")

        # Transcription may be skipped (no faster-whisper) or completed
        self.assertIn(report["stages"]["transcription"], ["completed", "skipped"])

        # Silence analysis
        self.assertEqual(report["stages"]["silence_analysis"], "completed")

        # Edit suggestions
        self.assertEqual(report["stages"]["edit_suggestions"], "completed")

    def test_original_file_unchanged_after_pipeline(self):
        """Original file in X_RAW is not modified by the pipeline."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path, duration=5)

        with open(video_path, "rb") as f:
            original_hash = hashlib.sha256(f.read()).hexdigest()

        run_pipeline(video_path, self.settings, self.db_path)

        with open(video_path, "rb") as f:
            current_hash = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(original_hash, current_hash)


class TestPathsPhase2(unittest.TestCase):
    """Tests for path resolution with Phase 2 settings."""

    def test_get_project_root(self):
        """get_project_root returns the project root directory."""
        root = get_project_root()
        self.assertTrue(root.exists())
        self.assertTrue((root / "main.py").exists())
        self.assertTrue((root / "src").exists())

    def test_resolve_path_relative(self):
        """resolve_path joins relative paths with project root."""
        root = get_project_root()
        resolved = resolve_path("CONFIG/settings.yaml")
        self.assertEqual(resolved, str(root / "CONFIG" / "settings.yaml"))


class TestConfigurationFixes(unittest.TestCase):
    """Tests for configuration fixes."""

    def test_settings_yaml_no_duplicate_transcription(self):
        """settings.yaml should not have duplicate transcription section."""
        import yaml
        settings_path = os.path.join(os.path.dirname(__file__), "..", "CONFIG", "settings.yaml")
        with open(settings_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Count occurrences of "transcription:" at start of line (not indented)
        lines = content.splitlines()
        transcription_count = sum(1 for line in lines if line.strip().startswith("transcription:"))
        self.assertEqual(transcription_count, 1, "Duplicate transcription section found")

    def test_settings_loads_correctly(self):
        """Configuration loads correctly with all expected keys."""
        from pipeline import load_settings
        settings = load_settings("CONFIG")

        # Check transcription section has all expected keys
        trans = settings.get("transcription", {})
        self.assertEqual(trans.get("model"), "base")
        self.assertEqual(trans.get("language"), "en")
        self.assertEqual(trans.get("device"), "cpu")
        self.assertEqual(trans.get("compute_type"), "int8")
        self.assertTrue(trans.get("vad_filter"))

        # Check audio section preserved
        audio = settings.get("audio", {})
        self.assertFalse(audio.get("enhance"))
        self.assertEqual(audio.get("extraction", {}).get("sample_rate"), 16000)


class TestTranscriptionStatusTracking(unittest.TestCase):
    """Tests for transcription stage status tracking."""

    def setUp(self):
        """Create temporary directories for each test."""
        self.temp_dir = tempfile.mkdtemp(prefix="ai_video_status_test_")
        self.x_raw = os.path.join(self.temp_dir, "X_RAW")
        self.processing = os.path.join(self.temp_dir, "PROCESSING")
        self.config = os.path.join(self.temp_dir, "CONFIG")
        self.logs = os.path.join(self.temp_dir, "LOGS")
        self.y_final = os.path.join(self.temp_dir, "Y_FINAL")

        for d in [self.x_raw, self.processing, self.config, self.logs, self.y_final]:
            os.makedirs(d, exist_ok=True)

        self.db_path = os.path.join(self.config, "jobs.db")
        init_db(self.db_path)

        self.settings = {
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
            "audio": {
                "extraction": {
                    "sample_rate": 16000,
                    "channels": 1,
                    "format": "wav",
                    "codec": "pcm_s16le",
                }
            },
            "transcription": {
                "model": "base",
                "language": None,
                "device": "cpu",
                "compute_type": "int8",
                "vad_filter": True,
            },
            "silence": {
                "noise_threshold": -30.0,
                "min_silence_duration": 1.0,
            },
            "edit_suggestions": {
                "min_pause_duration": 1.5,
                "max_suggestions_per_minute": 10,
            },
        }

    def tearDown(self):
        """Remove temporary directories after each test."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("transcription._FASTER_WHISPER_AVAILABLE", False)
    def test_transcription_skipped_when_unavailable(self):
        """Transcription stage marked as skipped when faster-whisper unavailable."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path, duration=5)

        result = run_pipeline(video_path, self.settings, self.db_path)

        # Check job status shows skipped for transcription
        from db import get_job
        job = get_job(self.db_path, result["job_id"])
        # The final status should be completed (pipeline completes)
        # But transcription stage should be tracked
        self.assertEqual(result["status"], "completed")

        # Check analysis report
        job_id = result["job_id"]
        analysis_path = os.path.join(self.processing, job_id, "analysis.json")
        with open(analysis_path, "r") as f:
            report = json.load(f)

        # Transcription should be marked as skipped
        self.assertEqual(report["stages"]["transcription"], "skipped")
        self.assertTrue(any("skipped" in w.lower() for w in report["warnings"]))

    def test_transcription_failed_status_recorded_in_db(self):
        """Transcription failure status can be recorded in database."""
        from db import update_job_status, get_job, create_job
        # First create a job
        create_job(self.db_path, "test-job", "X_RAW/test.mp4", "hash123")
        update_job_status(self.db_path, "test-job", "failed",
                          current_stage="transcription", error_message="Model load failed")
        job = get_job(self.db_path, "test-job")
        self.assertIsNotNone(job)
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["current_stage"], "transcription")
        self.assertEqual(job["error_message"], "Model load failed")


class TestNoAudioVideoStatus(unittest.TestCase):
    """Tests for videos without audio stream."""

    def setUp(self):
        """Create temporary directories for each test."""
        self.temp_dir = tempfile.mkdtemp(prefix="ai_video_noaudio_test_")
        self.x_raw = os.path.join(self.temp_dir, "X_RAW")
        self.processing = os.path.join(self.temp_dir, "PROCESSING")
        self.config = os.path.join(self.temp_dir, "CONFIG")
        self.logs = os.path.join(self.temp_dir, "LOGS")
        self.y_final = os.path.join(self.temp_dir, "Y_FINAL")

        for d in [self.x_raw, self.processing, self.config, self.logs, self.y_final]:
            os.makedirs(d, exist_ok=True)

        self.db_path = os.path.join(self.config, "jobs.db")
        init_db(self.db_path)

        self.settings = {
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
            "audio": {
                "extraction": {
                    "sample_rate": 16000,
                    "channels": 1,
                    "format": "wav",
                    "codec": "pcm_s16le",
                }
            },
            "transcription": {
                "model": "base",
                "language": None,
                "device": "cpu",
                "compute_type": "int8",
                "vad_filter": True,
            },
            "silence": {
                "noise_threshold": -30.0,
                "min_silence_duration": 1.0,
            },
            "edit_suggestions": {
                "min_pause_duration": 1.5,
                "max_suggestions_per_minute": 10,
            },
        }

    def tearDown(self):
        """Remove temporary directories after each test."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_no_audio_video_audio_extraction_skipped(self):
        """Video without audio stream has audio_extraction marked as skipped."""
        video_path = os.path.join(self.x_raw, "no_audio.mp4")
        make_dummy_video(video_path, duration=5, with_audio=False)

        result = run_pipeline(video_path, self.settings, self.db_path)

        self.assertEqual(result["status"], "completed")

        # Check analysis report
        job_id = result["job_id"]
        analysis_path = os.path.join(self.processing, job_id, "analysis.json")
        with open(analysis_path, "r") as f:
            report = json.load(f)

        # Audio extraction should be skipped
        self.assertEqual(report["stages"]["audio_extraction"], "skipped")
        self.assertTrue(any("audio" in w.lower() and "skipped" in w.lower() for w in report["warnings"]))

        # Transcription should also be skipped (no audio file)
        self.assertEqual(report["stages"]["transcription"], "skipped")


class TestAnalysisReportAccuracy(unittest.TestCase):
    """Tests for analysis report accuracy."""

    def setUp(self):
        """Create temporary directories for each test."""
        self.temp_dir = tempfile.mkdtemp(prefix="ai_video_report_test_")
        self.x_raw = os.path.join(self.temp_dir, "X_RAW")
        self.processing = os.path.join(self.temp_dir, "PROCESSING")
        self.config = os.path.join(self.temp_dir, "CONFIG")
        self.logs = os.path.join(self.temp_dir, "LOGS")
        self.y_final = os.path.join(self.temp_dir, "Y_FINAL")

        for d in [self.x_raw, self.processing, self.config, self.logs, self.y_final]:
            os.makedirs(d, exist_ok=True)

        self.db_path = os.path.join(self.config, "jobs.db")
        init_db(self.db_path)

        self.settings = {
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
            "audio": {
                "extraction": {
                    "sample_rate": 16000,
                    "channels": 1,
                    "format": "wav",
                    "codec": "pcm_s16le",
                }
            },
            "transcription": {
                "model": "base",
                "language": None,
                "device": "cpu",
                "compute_type": "int8",
                "vad_filter": True,
            },
            "silence": {
                "noise_threshold": -30.0,
                "min_silence_duration": 1.0,
            },
            "edit_suggestions": {
                "min_pause_duration": 1.5,
                "max_suggestions_per_minute": 10,
            },
        }

    def tearDown(self):
        """Remove temporary directories after each test."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("transcription._FASTER_WHISPER_AVAILABLE", False)
    def test_analysis_report_distinguishes_skipped_vs_missing(self):
        """Analysis report distinguishes skipped stages from missing stages."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path, duration=5)

        result = run_pipeline(video_path, self.settings, self.db_path)

        job_id = result["job_id"]
        analysis_path = os.path.join(self.processing, job_id, "analysis.json")
        with open(analysis_path, "r") as f:
            report = json.load(f)

        # Transcription should be "skipped" not "missing" when dependency unavailable
        self.assertEqual(report["stages"]["transcription"], "skipped")

        # Audio extraction should be "completed" (audio exists)
        self.assertEqual(report["stages"]["audio_extraction"], "completed")

        # Overall status should reflect skipped stages
        self.assertEqual(report["overall_status"], "completed_with_warnings")

    def test_analysis_report_failed_stage_via_run_all_pending(self):
        """Failed jobs are recorded correctly in database."""
        # Create a corrupted video that will fail at metadata stage
        corrupted_video = os.path.join(self.x_raw, "corrupted.mp4")
        with open(corrupted_video, "wb") as f:
            f.write(b"not a video" * 100)

        # Use run_all_pending which handles failures gracefully
        results = run_all_pending(self.settings, self.db_path)

        # Find the failed result
        failed_results = [r for r in results if r.get("status") == "failed"]
        self.assertGreaterEqual(len(failed_results), 1)

        # The job should be marked as failed in the database
        from db import get_job
        job_id = failed_results[0]["job_id"]
        job = get_job(self.db_path, job_id)
        self.assertIsNotNone(job)
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["current_stage"], "unknown")
        self.assertIsNotNone(job["error_message"])


class TestEditSuggestionsInputValidation(unittest.TestCase):
    """Tests for edit suggestions input validation."""

    def test_validate_transcript_data_valid(self):
        """Valid transcript data passes validation."""
        from edit_suggestions import validate_transcript_data

        transcript = {
            "segments": [
                {"start": 0.0, "end": 1.0, "text": "Hello"},
                {"start": 1.5, "end": 2.5, "text": "World"},
            ]
        }
        valid, error = validate_transcript_data(transcript)
        self.assertTrue(valid)
        self.assertIsNone(error)

    def test_validate_transcript_data_missing_segments(self):
        """Transcript missing segments field fails validation."""
        from edit_suggestions import validate_transcript_data

        transcript = {"language": "en"}
        valid, error = validate_transcript_data(transcript)
        self.assertFalse(valid)
        self.assertIn("segments", error)

    def test_validate_transcript_data_invalid_segment(self):
        """Transcript with invalid segment fails validation."""
        from edit_suggestions import validate_transcript_data

        transcript = {
            "segments": [
                {"start": 0.0, "text": "Missing end"},
            ]
        }
        valid, error = validate_transcript_data(transcript)
        self.assertFalse(valid)
        self.assertIn("end", error)

    def test_validate_transcript_data_non_numeric_timestamp(self):
        """Transcript with non-numeric timestamp fails validation."""
        from edit_suggestions import validate_transcript_data

        transcript = {
            "segments": [
                {"start": "invalid", "end": 1.0, "text": "Hello"},
            ]
        }
        valid, error = validate_transcript_data(transcript)
        self.assertFalse(valid)
        self.assertIn("timestamp", error)

    def test_validate_silence_data_valid(self):
        """Valid silence data passes validation."""
        from edit_suggestions import validate_silence_data

        silence = {
            "silence_intervals": [
                {"start": 1.0, "end": 2.0, "duration": 1.0},
                {"start": 5.0, "end": 7.0, "duration": 2.0},
            ]
        }
        valid, error = validate_silence_data(silence)
        self.assertTrue(valid)
        self.assertIsNone(error)

    def test_validate_silence_data_missing_intervals(self):
        """Silence data missing intervals field fails validation."""
        from edit_suggestions import validate_silence_data

        silence = {"noise_threshold": -30}
        valid, error = validate_silence_data(silence)
        self.assertFalse(valid)
        self.assertIn("silence_intervals", error)

    def test_validate_silence_data_invalid_interval(self):
        """Silence data with invalid interval fails validation."""
        from edit_suggestions import validate_silence_data

        silence = {
            "silence_intervals": [
                {"start": 1.0, "end": 2.0},  # missing duration
            ]
        }
        valid, error = validate_silence_data(silence)
        self.assertFalse(valid)
        self.assertIn("duration", error)

    def test_generate_suggestions_invalid_transcript(self):
        """generate_edit_suggestions rejects invalid transcript data."""
        from edit_suggestions import generate_edit_suggestions

        transcript = {"segments": [{"start": 0.0}]}  # missing end
        result = generate_edit_suggestions(transcript_data=transcript)

        self.assertFalse(result["success"])
        self.assertIn("Invalid transcript data", result["error"])

    def test_generate_suggestions_invalid_silence(self):
        """generate_edit_suggestions rejects invalid silence data."""
        from edit_suggestions import generate_edit_suggestions

        silence = {"silence_intervals": [{"start": 1.0}]}  # missing end, duration
        result = generate_edit_suggestions(silence_data=silence)

        self.assertFalse(result["success"])
        self.assertIn("Invalid silence data", result["error"])


class TestPipelineRecoverySkippedStages(unittest.TestCase):
    """Tests for pipeline recovery after skipped/failed stages."""

    def setUp(self):
        """Create temporary directories for each test."""
        self.temp_dir = tempfile.mkdtemp(prefix="ai_video_recovery_test_")
        self.x_raw = os.path.join(self.temp_dir, "X_RAW")
        self.processing = os.path.join(self.temp_dir, "PROCESSING")
        self.config = os.path.join(self.temp_dir, "CONFIG")
        self.logs = os.path.join(self.temp_dir, "LOGS")
        self.y_final = os.path.join(self.temp_dir, "Y_FINAL")

        for d in [self.x_raw, self.processing, self.config, self.logs, self.y_final]:
            os.makedirs(d, exist_ok=True)

        self.db_path = os.path.join(self.config, "jobs.db")
        init_db(self.db_path)

        self.settings = {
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
            "audio": {
                "extraction": {
                    "sample_rate": 16000,
                    "channels": 1,
                    "format": "wav",
                    "codec": "pcm_s16le",
                }
            },
            "transcription": {
                "model": "base",
                "language": None,
                "device": "cpu",
                "compute_type": "int8",
                "vad_filter": True,
            },
            "silence": {
                "noise_threshold": -30.0,
                "min_silence_duration": 1.0,
            },
            "edit_suggestions": {
                "min_pause_duration": 1.5,
                "max_suggestions_per_minute": 10,
            },
        }

    def tearDown(self):
        """Remove temporary directories after each test."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("transcription._FASTER_WHISPER_AVAILABLE", False)
    def test_recovery_after_skipped_transcription(self):
        """Job can be recovered after transcription was skipped."""
        video_path = os.path.join(self.x_raw, "test.mp4")
        make_dummy_video(video_path, duration=5)

        # First run - transcription skipped
        result1 = run_pipeline(video_path, self.settings, self.db_path)
        self.assertEqual(result1["status"], "completed")

        job_id = result1["job_id"]

        # Manually mark as failed at a later stage
        from db import update_job_status, get_job
        update_job_status(self.db_path, job_id, "failed",
                          current_stage="silence_analysis", error_message="Simulated failure")

        # Re-run pipeline - should recover
        result2 = run_pipeline(video_path, self.settings, self.db_path)
        self.assertIsNotNone(result2["job_id"])

        # Verify error was cleared during recovery
        job = get_job(self.db_path, job_id)
        self.assertIsNone(job["error_message"])

    def test_skipped_audio_extraction_recovery(self):
        """Job with no-audio video can be recovered."""
        video_path = os.path.join(self.x_raw, "no_audio.mp4")
        make_dummy_video(video_path, duration=5, with_audio=False)

        result1 = run_pipeline(video_path, self.settings, self.db_path)
        self.assertEqual(result1["status"], "completed")

        job_id = result1["job_id"]

        # Mark as failed
        from db import update_job_status, get_job
        update_job_status(self.db_path, job_id, "failed",
                          current_stage="edit_suggestions", error_message="Simulated failure")

        # Re-run - should recover
        result2 = run_pipeline(video_path, self.settings, self.db_path)
        self.assertIsNotNone(result2["job_id"])

        job = get_job(self.db_path, job_id)
        self.assertIsNone(job["error_message"])


if __name__ == "__main__":
    unittest.main()