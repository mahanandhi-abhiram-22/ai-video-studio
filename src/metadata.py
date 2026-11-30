"""Metadata extraction module for AI Video Studio.

Wraps FFprobe to read video metadata: resolution, FPS, duration,
codec, audio streams, orientation. Writes metadata.json to the
processing job folder.

Never modifies the source file. Only reads metadata.
"""

import json
import logging
import os
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


class FFmpegNotFoundError(Exception):
    """Raised when FFmpeg or FFprobe is not available on the system."""
    pass


def check_ffmpeg_available(ffmpeg_exe: str = "ffmpeg",
                           ffprobe_exe: str = "ffprobe") -> None:
    """Verify FFmpeg and FFprobe are installed and accessible.

    Raises FFmpegNotFoundError with a clear message if either is missing.
    """
    missing = []
    for exe in (ffmpeg_exe, ffprobe_exe):
        try:
            subprocess.run(
                [exe, "-version"],
                capture_output=True,
                check=False,
            )
        except FileNotFoundError:
            missing.append(exe)

    if missing:
        tools = ", ".join(missing)
        msg = (
            f"FFmpeg tool(s) not found: {tools}. "
            "Install FFmpeg from https://ffmpeg.org/download.html and "
            "add it to your system PATH, or set the full path in CONFIG/settings.yaml."
        )
        logger.error(msg)
        raise FFmpegNotFoundError(msg)


def run_ffprobe(ffprobe_exe: str, input_path: str) -> dict:
    """Run FFprobe on a video file and return parsed JSON metadata.

    Raises FFmpegNotFoundError if FFprobe is not installed.
    Raises RuntimeError if FFprobe fails (e.g. corrupted file).
    """
    check_ffmpeg_available(ffprobe_exe=ffprobe_exe)

    cmd = [
        ffprobe_exe,
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        input_path,
    ]

    logger.info("Running FFprobe on %s", input_path)
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        raise FFmpegNotFoundError(
            f"FFprobe not found: {ffprobe_exe}. "
            "Install FFmpeg and add it to PATH."
        )

    if result.returncode != 0:
        error_msg = result.stderr.strip() or f"FFprobe exited with code {result.returncode}"
        logger.error("FFprobe failed for %s: %s", input_path, error_msg)
        raise RuntimeError(f"FFprobe failed: {error_msg}")

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse FFprobe output: %s", exc)
        raise RuntimeError(f"Failed to parse FFprobe output: {exc}")


def extract_metadata(ffprobe_data: dict) -> dict:
    """Extract useful metadata fields from FFprobe JSON output.

    Returns a dict with:
      - duration: float (seconds)
      - width: int
      - height: int
      - fps: float
      - video_codec: str
      - audio_codec: str | None
      - audio_sample_rate: str | None
      - audio_channels: int | None
      - size_bytes: int
      - format_name: str
      - rotation: int | None (degrees, from side data)
    """
    format_info = ffprobe_data.get("format", {})
    streams = ffprobe_data.get("streams", [])

    # Find video stream
    video_stream = None
    audio_stream = None
    for stream in streams:
        codec_type = stream.get("codec_type")
        if codec_type == "video" and video_stream is None:
            video_stream = stream
        elif codec_type == "audio" and audio_stream is None:
            audio_stream = stream

    metadata = {
        "duration": None,
        "width": None,
        "height": None,
        "fps": None,
        "video_codec": None,
        "audio_codec": None,
        "audio_sample_rate": None,
        "audio_channels": None,
        "size_bytes": None,
        "format_name": None,
        "rotation": None,
    }

    # Format-level info
    if format_info:
        metadata["duration"] = _safe_float(format_info.get("duration"))
        metadata["size_bytes"] = _safe_int(format_info.get("size"))
        metadata["format_name"] = format_info.get("format_name")

    # Video stream info
    if video_stream:
        metadata["width"] = _safe_int(video_stream.get("width"))
        metadata["height"] = _safe_int(video_stream.get("height"))
        metadata["video_codec"] = video_stream.get("codec_name")

        # Parse FPS from avg_frame_rate or r_frame_rate (e.g. "30/1")
        fps = _parse_fps(
            video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")
        )
        metadata["fps"] = fps

        # Rotation from side_data_list
        side_data = video_stream.get("side_data_list", [])
        for sd in side_data:
            if sd.get("side_data_type") == "Display Matrix":
                rotation = _extract_rotation(sd)
                if rotation is not None:
                    metadata["rotation"] = rotation

    # Audio stream info
    if audio_stream:
        metadata["audio_codec"] = audio_stream.get("codec_name")
        metadata["audio_sample_rate"] = audio_stream.get("sample_rate")
        metadata["audio_channels"] = _safe_int(audio_stream.get("channels"))

    return metadata


def _safe_float(value) -> float | None:
    """Safely convert a value to float."""
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _safe_int(value) -> int | None:
    """Safely convert a value to int."""
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        try:
            return int(float(value))
        except (ValueError, TypeError):
            return None


def _parse_fps(rate_str: str | None) -> float | None:
    """Parse a frame rate string like '30/1' or '60000/1001' into a float."""
    if not rate_str or rate_str == "0/0":
        return None
    try:
        parts = rate_str.split("/")
        if len(parts) == 2:
            num = float(parts[0])
            den = float(parts[1])
            if den == 0:
                return None
            return num / den
        return float(rate_str)
    except (ValueError, TypeError):
        return None


def _extract_rotation(side_data: dict) -> int | None:
    """Extract rotation angle from Display Matrix side data."""
    try:
        # FFprobe display matrix rotation is stored in various fields
        # Look for 'rotation' field directly
        if "rotation" in side_data:
            return int(side_data["rotation"])
        # Try to compute from displaymatrix values
        displaymatrix = side_data.get("displaymatrix")
        if displaymatrix:
            # The matrix is typically: 00000000: 00010000 00000000 00000000
            #                                      00000000 00010000 00000000
            #                                      00000000 00000000 40000000
            # Rotation can be derived but is complex; skip for now
            pass
    except (ValueError, TypeError):
        pass
    return None


def extract_metadata_file(input_path: str,
                          ffprobe_exe: str = "ffprobe",
                          output_path: str | None = None) -> dict:
    """Extract metadata from a video file and optionally save to JSON.

    Args:
        input_path: Path to the video file.
        ffprobe_exe: Path or name of ffprobe executable.
        output_path: If provided, write metadata JSON to this path.

    Returns the metadata dict.
    """
    ffprobe_data = run_ffprobe(ffprobe_exe, input_path)
    metadata = extract_metadata(ffprobe_data)
    metadata["source_file"] = os.path.abspath(input_path)
    metadata["extracted_with"] = "ffprobe"

    if output_path:
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        logger.info("Metadata written to %s", output_path)

    return metadata