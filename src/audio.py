"""Audio extraction module for AI Video Studio.

Extracts audio from working video files using FFmpeg.
Saves audio as WAV (16kHz, mono) suitable for speech transcription.

Original video files are never modified.
"""

import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


class FFmpegNotFoundError(Exception):
    """Raised when FFmpeg is not available on the system."""
    pass


class AudioExtractionError(Exception):
    """Raised when audio extraction fails."""
    pass


def check_ffmpeg_available(ffmpeg_exe: str = "ffmpeg") -> None:
    """Verify FFmpeg is installed and accessible.

    Raises FFmpegNotFoundError with a clear message if missing.
    """
    try:
        subprocess.run(
            [ffmpeg_exe, "-version"],
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        msg = (
            f"FFmpeg not found: {ffmpeg_exe}. "
            "Install FFmpeg from https://ffmpeg.org/download.html and "
            "add it to your system PATH, or set the full path in CONFIG/settings.yaml."
        )
        logger.error(msg)
        raise FFmpegNotFoundError(msg)


def has_audio_stream(ffprobe_data: dict) -> bool:
    """Check if FFprobe metadata indicates the video has an audio stream.

    Returns True if at least one audio stream exists, False otherwise.
    """
    streams = ffprobe_data.get("streams", [])
    for stream in streams:
        if stream.get("codec_type") == "audio":
            return True
    return False


def extract_audio(
    input_path: str,
    output_path: str,
    ffmpeg_exe: str = "ffmpeg",
    sample_rate: int = 16000,
    channels: int = 1,
    audio_format: str = "wav",
    audio_codec: str = "pcm_s16le",
) -> dict:
    """Extract audio from a video file using FFmpeg.

    Args:
        input_path: Path to the source video file (working copy).
        output_path: Path where the extracted audio will be saved.
        ffmpeg_exe: Path or name of ffmpeg executable.
        sample_rate: Audio sample rate in Hz (16000 is optimal for Whisper).
        channels: Number of audio channels (1 = mono).
        audio_format: Output format (wav).
        audio_codec: Audio codec (pcm_s16le = uncompressed WAV).

    Returns a dict with extraction info:
      - output_path: Path to extracted audio file
      - sample_rate: Actual sample rate
      - channels: Actual channel count
      - format: Output format
      - size_bytes: File size in bytes
      - duration_seconds: Audio duration (from metadata)
      - success: Boolean indicating if extraction succeeded

    Raises:
        FFmpegNotFoundError: If FFmpeg is not installed.
        AudioExtractionError: If extraction fails or output is invalid.
    """
    check_ffmpeg_available(ffmpeg_exe)

    # Ensure output directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Use a temp file for atomic write (prevents partial output on failure)
    fd, temp_path = tempfile.mkstemp(
        dir=output_dir or ".", prefix=".tmp_audio_", suffix=f".{audio_format}"
    )
    os.close(fd)

    try:
        cmd = [
            ffmpeg_exe,
            "-y",  # Overwrite output without asking
            "-i", input_path,
            "-vn",  # No video
            "-acodec", audio_codec,
            "-ar", str(sample_rate),
            "-ac", str(channels),
            "-f", audio_format,
            temp_path,
        ]

        logger.info("Extracting audio from %s to %s", input_path, output_path)
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            error_msg = result.stderr.strip() or f"FFmpeg exited with code {result.returncode}"
            logger.error("Audio extraction failed for %s: %s", input_path, error_msg)
            raise AudioExtractionError(f"FFmpeg extraction failed: {error_msg}")

        # Atomic rename: temp file -> final destination
        os.replace(temp_path, output_path)
        temp_path = None  # Mark as moved so cleanup doesn't try to remove it

        # Validate the output file exists and is non-empty
        if not os.path.exists(output_path):
            raise AudioExtractionError("Output audio file was not created")

        file_size = os.path.getsize(output_path)
        if file_size == 0:
            raise AudioExtractionError("Output audio file is empty")

        # Try to get duration from FFprobe for the extracted audio
        duration = None
        try:
            from metadata import run_ffprobe, extract_metadata
            probe_data = run_ffprobe("ffprobe", output_path)
            audio_meta = extract_metadata(probe_data)
            duration = audio_meta.get("duration")
        except Exception:
            # Duration is optional; don't fail extraction if we can't read it
            logger.debug("Could not determine audio duration")

        extraction_info = {
            "output_path": os.path.abspath(output_path),
            "sample_rate": sample_rate,
            "channels": channels,
            "format": audio_format,
            "codec": audio_codec,
            "size_bytes": file_size,
            "duration_seconds": duration,
            "success": True,
        }

        logger.info(
            "Audio extracted successfully: %s bytes, %s Hz, %s channel(s)",
            file_size, sample_rate, channels,
        )
        return extraction_info

    except BaseException:
        # Clean up temp file if it still exists
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        raise


def extract_audio_from_job(
    job_id: str,
    processing_dir: str,
    settings: dict,
    metadata: dict | None = None,
) -> dict:
    """Extract audio for a pipeline job.

    Reads the working copy from PROCESSING/<job_id>/input.mp4
    and saves audio to PROCESSING/<job_id>/audio.wav.

    Args:
        job_id: The job identifier.
        processing_dir: Path to the PROCESSING directory.
        settings: Pipeline settings dict (contains ffmpeg and audio config).
        metadata: Optional metadata dict from Phase 1 (to check for audio stream).

    Returns a dict with extraction info and status.
    """
    ffmpeg_cfg = settings.get("ffmpeg", {})
    audio_cfg = settings.get("audio", {}).get("extraction", {})

    ffmpeg_exe = ffmpeg_cfg.get("ffmpeg_exe", "ffmpeg")
    sample_rate = audio_cfg.get("sample_rate", 16000)
    channels = audio_cfg.get("channels", 1)
    audio_format = audio_cfg.get("format", "wav")
    audio_codec = audio_cfg.get("codec", "pcm_s16le")

    job_dir = os.path.join(processing_dir, job_id)
    input_path = os.path.join(job_dir, "input.mp4")
    output_path = os.path.join(job_dir, "audio.wav")

    if not os.path.exists(input_path):
        return {
            "success": False,
            "error": f"Working copy not found: {input_path}",
            "output_path": None,
        }

    # Check if video has an audio stream (from Phase 1 metadata)
    if metadata is not None:
        if not metadata.get("audio_codec"):
            logger.warning(
                "Job %s: no audio stream detected in metadata; skipping audio extraction",
                job_id,
            )
            return {
                "success": False,
                "error": "No audio stream in source video",
                "output_path": None,
                "no_audio_stream": True,
            }

    try:
        result = extract_audio(
            input_path=input_path,
            output_path=output_path,
            ffmpeg_exe=ffmpeg_exe,
            sample_rate=sample_rate,
            channels=channels,
            audio_format=audio_format,
            audio_codec=audio_codec,
        )
        result["job_id"] = job_id
        return result
    except FFmpegNotFoundError as exc:
        return {
            "success": False,
            "error": str(exc),
            "output_path": None,
            "job_id": job_id,
        }
    except AudioExtractionError as exc:
        return {
            "success": False,
            "error": str(exc),
            "output_path": None,
            "job_id": job_id,
        }