"""Silence detection module for AI Video Studio.

Uses FFmpeg's silencedetect filter to find silent intervals in audio.

Silence detection is an analysis tool only. A pause in speech does not
necessarily mean it should be removed. Results are suggestions for review.
"""

import json
import logging
import os
import re
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


class SilenceDetectionError(Exception):
    """Raised when silence detection fails."""
    pass


class FFmpegNotFoundError(Exception):
    """Raised when FFmpeg is not available."""
    pass


def check_ffmpeg_available(ffmpeg_exe: str = "ffmpeg") -> None:
    """Verify FFmpeg is installed and accessible.

    Raises FFmpegNotFoundError if missing.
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
            "add it to your system PATH."
        )
        logger.error(msg)
        raise FFmpegNotFoundError(msg)


def detect_silence(
    audio_path: str,
    ffmpeg_exe: str = "ffmpeg",
    noise_threshold: float = -30.0,
    min_silence_duration: float = 1.0,
) -> dict:
    """Detect silent intervals in an audio file using FFmpeg's silencedetect.

    Args:
        audio_path: Path to the audio file (WAV format).
        ffmpeg_exe: Path or name of ffmpeg executable.
        noise_threshold: Noise threshold in dB (e.g. -30 dB).
                         Lower values = stricter (only very quiet is silence).
        min_silence_duration: Minimum silence duration in seconds.
                              Shorter pauses are ignored.

    Returns a dict with:
      - audio_path: Path to analyzed audio file
      - noise_threshold: Threshold used
      - min_silence_duration: Minimum duration used
      - silence_intervals: List of {start, end, duration} dicts
      - total_silence_duration: Sum of all silence durations
      - silence_count: Number of silence intervals found
      - success: Boolean
      - error: Error message if failed

    Raises:
        FFmpegNotFoundError: If FFmpeg is not installed.
        SilenceDetectionError: If detection fails.
    """
    check_ffmpeg_available(ffmpeg_exe)

    if not os.path.exists(audio_path):
        raise SilenceDetectionError(f"Audio file not found: {audio_path}")

    logger.info(
        "Detecting silence in %s (threshold=%sdB, min_duration=%ss)",
        audio_path, noise_threshold, min_silence_duration,
    )

    # FFmpeg silencedetect outputs to stderr
    # silence_start and silence_end events are logged
    cmd = [
        ffmpeg_exe,
        "-i", audio_path,
        "-af", f"silencedetect=n={noise_threshold}dB:d={min_silence_duration}",
        "-f", "null",
        "-",
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        raise FFmpegNotFoundError(
            f"FFmpeg not found: {ffmpeg_exe}"
        )

    if result.returncode != 0:
        # silencedetect sometimes returns non-zero even with valid output
        # Check if we got useful silence data from stderr
        stderr = result.stderr
        if "silence_start" not in stderr and "silence_end" not in stderr:
            error_msg = stderr.strip() or f"FFmpeg exited with code {result.returncode}"
            logger.error("Silence detection failed for %s: %s", audio_path, error_msg)
            raise SilenceDetectionError(f"Silence detection failed: {error_msg}")

    # Parse silence_start and silence_end from FFmpeg stderr
    silence_intervals = []
    current_silence_start = None

    # Regex patterns for FFmpeg silencedetect output
    silence_start_pattern = re.compile(r"silence_start: ([0-9.]+)")
    silence_end_pattern = re.compile(r"silence_end: ([0-9.]+) \| silence_duration: ([0-9.]+)")

    for line in result.stderr.splitlines():
        start_match = silence_start_pattern.search(line)
        if start_match:
            current_silence_start = float(start_match.group(1))
            continue

        end_match = silence_end_pattern.search(line)
        if end_match and current_silence_start is not None:
            silence_end = float(end_match.group(1))
            silence_duration = float(end_match.group(2))
            silence_intervals.append({
                "start": current_silence_start,
                "end": silence_end,
                "duration": silence_duration,
            })
            current_silence_start = None

    # Calculate totals
    total_silence_duration = sum(interval["duration"] for interval in silence_intervals)

    result_data = {
        "audio_path": os.path.abspath(audio_path),
        "noise_threshold": noise_threshold,
        "min_silence_duration": min_silence_duration,
        "silence_intervals": silence_intervals,
        "total_silence_duration": total_silence_duration,
        "silence_count": len(silence_intervals),
        "success": True,
        "error": None,
    }

    logger.info(
        "Silence detection complete: %d intervals, %.2f seconds total silence",
        len(silence_intervals), total_silence_duration,
    )
    return result_data


def detect_silence_for_job(
    job_id: str,
    processing_dir: str,
    settings: dict,
) -> dict:
    """Detect silence for a pipeline job.

    Reads audio from PROCESSING/<job_id>/audio.wav
    and saves results to PROCESSING/<job_id>/silence.json.

    Args:
        job_id: The job identifier.
        processing_dir: Path to the PROCESSING directory.
        settings: Pipeline settings dict.

    Returns a dict with silence detection info and status.
    """
    silence_cfg = settings.get("silence", {})
    ffmpeg_cfg = settings.get("ffmpeg", {})

    ffmpeg_exe = ffmpeg_cfg.get("ffmpeg_exe", "ffmpeg")
    noise_threshold = silence_cfg.get("noise_threshold", -30.0)
    min_silence_duration = silence_cfg.get("min_silence_duration", 1.0)

    job_dir = os.path.join(processing_dir, job_id)
    audio_path = os.path.join(job_dir, "audio.wav")
    silence_path = os.path.join(job_dir, "silence.json")

    if not os.path.exists(audio_path):
        return {
            "success": False,
            "error": f"Audio file not found: {audio_path}",
            "output_path": None,
            "job_id": job_id,
        }

    try:
        result = detect_silence(
            audio_path=audio_path,
            ffmpeg_exe=ffmpeg_exe,
            noise_threshold=noise_threshold,
            min_silence_duration=min_silence_duration,
        )

        # Save silence results to JSON
        silence_data = {
            "job_id": job_id,
            "audio_path": result.get("audio_path"),
            "noise_threshold": result.get("noise_threshold"),
            "min_silence_duration": result.get("min_silence_duration"),
            "silence_intervals": result.get("silence_intervals", []),
            "total_silence_duration": result.get("total_silence_duration", 0),
            "silence_count": result.get("silence_count", 0),
            "success": result.get("success", False),
            "error": result.get("error"),
        }

        os.makedirs(job_dir, exist_ok=True)

        with open(silence_path, "w", encoding="utf-8") as f:
            json.dump(silence_data, f, indent=2, ensure_ascii=False)

        result["job_id"] = job_id
        result["output_path"] = silence_path
        result["silence_path"] = silence_path

        logger.info(
            "Silence results saved to %s (%d intervals)",
            silence_path, result.get("silence_count", 0),
        )
        return result

    except (FFmpegNotFoundError, SilenceDetectionError) as exc:
        logger.error("Silence detection failed for job %s: %s", job_id, exc)
        return {
            "success": False,
            "error": str(exc),
            "output_path": None,
            "job_id": job_id,
        }