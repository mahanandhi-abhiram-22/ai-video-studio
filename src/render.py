"""First safe video rendering engine for AI Video Studio (Phase 4.0).

This module assembles the keep segments from a compiled EditPlan into a new,
separate video file using FFmpeg. It performs only read operations on the
source media and never modifies the source video, the EDL, or the job database.

The rendered result is written to a temporary file inside the destination
directory and atomically promoted to the final filename only after FFmpeg
succeeds and the rendered file passes FFprobe validation.
"""

import logging
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Sequence

from edl import EditPlan, EditSegment
from metadata import (
    FFmpegNotFoundError,
    check_ffmpeg_available,
    run_ffprobe,
)


def _fps_from_rate(rate_str) -> float | None:
    """Parse a frame rate string like '30/1' into a float, or None."""
    if not rate_str or rate_str == "0/0":
        return None
    try:
        parts = str(rate_str).split("/")
        if len(parts) == 2:
            return float(parts[0]) / float(parts[1])
        return float(rate_str)
    except (ValueError, TypeError, ZeroDivisionError):
        return None

logger = logging.getLogger(__name__)

# Default encoding configuration. These match CONFIG/settings.yaml rendering
# defaults and can be overridden by callers.
DEFAULT_VIDEO_CODEC = "libx264"
DEFAULT_AUDIO_CODEC = "aac"
DEFAULT_CRF = 23
DEFAULT_PRESET = "medium"

RENDERED_FILENAME = "edited_video.mp4"

# Duration tolerance: the rendered duration must be within this many seconds
# (or this fraction of the planned kept duration, whichever is larger) of the
# EditPlan's kept duration. Encoding adds only a negligible overhead, so this
# is a wide, sensible tolerance.
_DURATION_TOLERANCE_ABS = 1.0
_DURATION_TOLERANCE_REL = 0.10

# Stream-duration tolerances. Stream durations can differ slightly from the
# planned kept duration because of encoder delay, time-base rounding, and
# normal codec behavior, so only significant discrepancies fail validation.
_VIDEO_STREAM_DURATION_TOLERANCE_ABS = 0.25
_AUDIO_STREAM_DURATION_TOLERANCE_ABS = 1.0
_AUDIO_STREAM_DURATION_TOLERANCE_REL = 0.10

# A/V start-time alignment tolerance. Normal FFmpeg encoding can introduce
# small start-time offsets due to encoder delay (e.g. AAC priming samples),
# container timestamps, and time-base rounding. This tolerance should be
# generous enough to accept normal behavior but catch significant misalignment.
_AV_START_TIME_TOLERANCE_ABS = 0.10

# Tolerance for the upper bound when validating keep-segment timestamps against
# the plan's declared source duration. Mirrors the EDL's own end-vs-source
# tolerance so a segment ending exactly at the source duration is accepted while
# a segment that runs past the source is rejected before any FFmpeg work.
_SOURCE_DURATION_EPS = 0.01


class RenderError(Exception):
    """Raised when rendering cannot proceed or fails validation."""


@dataclass
class RenderResult:
    """Outcome of a successful render."""

    job_id: str
    output_path: str
    output_size_bytes: int
    duration_seconds: float
    has_video: bool
    has_audio: bool
    video_codec: str | None
    audio_codec: str | None
    kept_duration: float
    keep_segments: list[tuple[float, float]]


def _safe_float(value) -> float | None:
    """Safely convert a value to float, returning None on failure."""
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _resolve(path: str) -> str:
    """Return an absolute, normalized path for *path*."""
    return os.path.abspath(path)


def _has_audio_stream(ffprobe_exe: str, source_path: str) -> bool:
    """Return True if the source file contains at least one audio stream."""
    data = run_ffprobe(ffprobe_exe, source_path)
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "audio":
            return True
    return False


def _build_filter_complex(keeps: Sequence[EditSegment], has_audio: bool) -> str:
    """Build an FFmpeg filter graph that trims and concatenates the keeps.

    Each keep segment is trimmed from the source and its timestamps are reset
    to start at zero. The segments are then concatenated in chronological
    order. Video and audio are processed separately so synchronization is
    preserved per segment.

    Output frame-rate policy
    ------------------------
    The renderer preserves the source's frame timing (constant or variable);
    it does not force a constant output frame rate. To keep the concatenated
    video aligned with the audio and with the plan's kept duration, each video
    segment's final frame is held (``tpad`` cloning the last frame) so the
    segment spans its exact planned ``duration``, then re-trimmed to that exact
    length. For constant-frame-rate sources whose frames already fill the whole
    segment this is a no-op; for variable-frame-rate (VFR) sources it closes the
    tail gap that ``trim`` (whose ``end`` is exclusive) would otherwise leave
    after the last frame, which previously made the video progressively shorter
    than the audio and caused A/V drift across cuts.
    """
    parts: list[str] = []
    video_labels: list[str] = []
    audio_labels: list[str] = []

    for index, seg in enumerate(keeps):
        v_label = f"v{index}"
        seg_duration = seg.duration
        parts.append(
            f"[0:v]trim=start={seg.start}:end={seg.end},setpts=PTS-STARTPTS,"
            f"tpad=stop_mode=clone:stop_duration={seg_duration},"
            f"trim=0:{seg_duration},setpts=PTS-STARTPTS[{v_label}]"
        )
        video_labels.append(f"[{v_label}]")
        if has_audio:
            a_label = f"a{index}"
            parts.append(
                f"[0:a]atrim=start={seg.start}:end={seg.end},asetpts=PTS-STARTPTS[{a_label}]"
            )
            audio_labels.append(f"[{a_label}]")

    video_concat = "".join(video_labels) + f"concat=n={len(keeps)}:v=1:a=0[v]"
    parts.append(video_concat)

    if has_audio:
        audio_concat = "".join(audio_labels) + f"concat=n={len(keeps)}:v=0:a=1[a]"
        parts.append(audio_concat)

    return ";".join(parts)


def _ffmpeg_command(
    ffmpeg_exe: str,
    source_path: str,
    filter_complex: str,
    output_path: str,
    has_audio: bool,
    video_codec: str,
    audio_codec: str,
    crf: int,
    preset: str,
) -> list[str]:
    """Build an explicit FFmpeg argument list (no shell execution)."""
    cmd: list[str] = [
        ffmpeg_exe,
        "-v",
        "error",
        "-y",
        "-nostdin",
        "-i",
        source_path,
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
    ]
    if has_audio:
        cmd.extend(["-map", "[a]", "-c:a", audio_codec])
    else:
        cmd.append("-an")

    cmd.extend(
        [
            "-c:v",
            video_codec,
            "-crf",
            str(crf),
            "-preset",
            preset,
            "-movflags",
            "+faststart",
            output_path,
        ]
    )
    return cmd


def _stream_duration(stream: dict) -> float | None:
    """Return a stream's duration in seconds, or None if unavailable."""
    duration = _safe_float(stream.get("duration"))
    if duration is not None:
        return duration
    nb_frames = _safe_float(stream.get("nb_frames"))
    fps = _stream_fps(stream)
    if nb_frames is not None and fps:
        return nb_frames / fps
    return None


def _stream_fps(stream: dict) -> float | None:
    """Return a stream's frame rate, or None if unavailable."""
    return _fps_from_rate(stream.get("r_frame_rate") or stream.get("avg_frame_rate"))


def _stream_sample_rate(stream: dict) -> float | None:
    """Return a stream's sample rate in Hz, or None if unavailable."""
    return _safe_float(stream.get("sample_rate"))


def _stream_start_time(stream: dict) -> float | None:
    """Return a stream's start time in seconds, or None if unavailable."""
    return _safe_float(stream.get("start_time"))


def _video_duration_tolerance(expected_duration: float, fps: float | None) -> float:
    """Return a generous tolerance for video stream duration (at least 2 frames)."""
    if fps:
        return max(2.0 / fps, _VIDEO_STREAM_DURATION_TOLERANCE_ABS)
    return _VIDEO_STREAM_DURATION_TOLERANCE_ABS


def _validate_rendered_output(
    ffprobe_exe: str,
    output_path: str,
    expected_duration: float,
) -> dict:
    """Validate the rendered file with FFprobe.

    Returns the parsed FFprobe data. Raises RenderError on any validation
    failure.
    """
    if not os.path.exists(output_path):
        raise RenderError(f"Rendered output was not created: {output_path}")

    size = os.path.getsize(output_path)
    if size <= 0:
        raise RenderError(f"Rendered output is empty: {output_path}")

    try:
        data = run_ffprobe(ffprobe_exe, output_path)
    except (FFmpegNotFoundError, RuntimeError) as exc:
        raise RenderError(f"FFprobe validation failed for {output_path}: {exc}") from exc

    streams = data.get("streams", []) or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not video_streams:
        raise RenderError(
            f"Rendered output contains no video stream: {output_path}"
        )

    format_info = data.get("format", {}) or {}
    container_duration = _safe_float(format_info.get("duration"))

    if container_duration is not None:
        tolerance = max(_DURATION_TOLERANCE_ABS, expected_duration * _DURATION_TOLERANCE_REL)
        if abs(container_duration - expected_duration) > tolerance:
            raise RenderError(
                f"Rendered container duration {container_duration:.3f}s is not consistent "
                f"with the planned kept duration {expected_duration:.3f}s "
                f"(tolerance {tolerance:.3f}s): {output_path}"
            )

    # --- Stream-level validation -------------------------------------------
    video_stream = video_streams[0]
    video_duration = _stream_duration(video_stream)
    video_fps = _stream_fps(video_stream)

    validated_any = container_duration is not None

    if video_duration is not None:
        validated_any = True
        tolerance = _video_duration_tolerance(expected_duration, video_fps)
        if abs(video_duration - expected_duration) > tolerance:
            raise RenderError(
                f"Video stream duration {video_duration:.3f}s is not consistent "
                f"with the planned kept duration {expected_duration:.3f}s "
                f"(tolerance {tolerance:.3f}s): {output_path}"
            )

    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    audio_sample_rate = None
    if audio_streams:
        audio_sample_rate = _stream_sample_rate(audio_streams[0])
        audio_duration = _stream_duration(audio_streams[0])
        if audio_duration is not None:
            validated_any = True
            tolerance = max(
                _AUDIO_STREAM_DURATION_TOLERANCE_ABS,
                expected_duration * _AUDIO_STREAM_DURATION_TOLERANCE_REL,
            )
            if abs(audio_duration - expected_duration) > tolerance:
                raise RenderError(
                    f"Audio stream duration {audio_duration:.3f}s is not consistent "
                    f"with the planned kept duration {expected_duration:.3f}s "
                    f"(tolerance {tolerance:.3f}s): {output_path}"
                )

    # --- A/V start-time alignment validation ---------------------------------
    if audio_streams:
        video_start = _stream_start_time(video_stream)
        audio_start = _stream_start_time(audio_streams[0])
        if video_start is not None and audio_start is not None:
            av_offset = abs(video_start - audio_start)
            if av_offset > _AV_START_TIME_TOLERANCE_ABS:
                raise RenderError(
                    f"Audio/video start-time offset {av_offset:.3f}s exceeds tolerance "
                    f"{_AV_START_TIME_TOLERANCE_ABS:.3f}s "
                    f"(video start: {video_start:.3f}s, audio start: {audio_start:.3f}s): {output_path}"
                )

    if not validated_any:
        raise RenderError(f"Could not determine duration of {output_path}")

    return data


def _cleanup_file(file_path: str) -> None:
    """Remove *file_path* if it exists, ignoring errors."""
    try:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
    except OSError:
        logger.debug("Could not clean up temporary file %s", file_path)


def _validate_keep_segments(
    keeps: Sequence[EditSegment], source_duration
) -> None:
    """Validate that every keep segment is a well-formed, in-bounds interval.

    Malformed segments are rejected up front with a clear error, before any
    FFmpeg work. Without this check, FFmpeg's ``trim`` clamps out-of-range
    timestamps and ``tpad`` pads the tail, so a segment with a negative start
    or an end beyond the source duration is silently rendered as a shorter real
    span plus a frozen tail. That misleading output can still satisfy the
    stream-duration validation (the frozen tail matches the planned duration
    while the audio is short), so it must be caught here instead.

    A zero-length segment (``start == end``) is left untouched: the concat
    filter already ignores it, so it renders safely and is not an error.
    """
    source_limit: float | None
    try:
        source_limit = float(source_duration)
    except (TypeError, ValueError):
        source_limit = None
    if source_limit is not None and not math.isfinite(source_limit):
        source_limit = None

    for seg in keeps:
        start = seg.start
        end = seg.end
        if not (math.isfinite(start) and math.isfinite(end)):
            raise RenderError(
                f"Keep segment has a non-finite timestamp: "
                f"start={start}, end={end}"
            )
        if start < 0:
            raise RenderError(
                f"Keep segment start must be non-negative: "
                f"start={start}, end={end}"
            )
        if end < start:
            raise RenderError(
                f"Keep segment end must be >= start: "
                f"start={start}, end={end}"
            )
        if source_limit is not None and end > source_limit + _SOURCE_DURATION_EPS:
            raise RenderError(
                f"Keep segment end {end} exceeds the source duration "
                f"{source_limit}: start={start}, end={end}"
            )


def render_edit_plan(
    source_path: str,
    edit_plan: EditPlan,
    output_path: str,
    ffmpeg_exe: str = "ffmpeg",
    ffprobe_exe: str = "ffprobe",
    video_codec: str = DEFAULT_VIDEO_CODEC,
    audio_codec: str = DEFAULT_AUDIO_CODEC,
    crf: int = DEFAULT_CRF,
    preset: str = DEFAULT_PRESET,
) -> RenderResult:
    """Render the keep segments of *edit_plan* into a new video file.

    Args:
        source_path: Path to the original source video (read-only).
        edit_plan: Compiled EditPlan whose keep segments are rendered.
        output_path: Final rendered output path (must differ from source).
        ffmpeg_exe: FFmpeg executable name or path.
        ffprobe_exe: FFprobe executable name or path.
        video_codec: Video encoder (default libx264).
        audio_codec: Audio encoder (default aac).
        crf: Constant rate factor for video encoding.
        preset: FFmpeg encoder preset.

    Returns:
        A RenderResult describing the rendered output.

    Raises:
        RenderError: If validation fails or rendering cannot proceed safely.
        FFmpegNotFoundError: If FFmpeg or FFprobe is not available.
    """
    source_path = _resolve(source_path)
    output_path = _resolve(output_path)

    # --- Source protection -------------------------------------------------
    if not os.path.exists(source_path):
        raise RenderError(f"Source video not found: {source_path}")
    if not os.path.isfile(source_path):
        raise RenderError(f"Source path is not a regular file: {source_path}")

    if os.path.normcase(source_path) == os.path.normcase(output_path):
        raise RenderError(
            f"Output path is the same as the source file: {source_path}"
        )

    source_dir = os.path.dirname(source_path)
    output_dir = os.path.dirname(output_path)
    if os.path.normcase(source_dir) == os.path.normcase(output_dir):
        raise RenderError(
            "Output directory must not be the same as the source directory; "
            "refusing to render next to the original media."
        )

    # --- Plan validation ---------------------------------------------------
    if edit_plan is None:
        raise RenderError("Edit plan is required")
    if not edit_plan.keeps:
        raise RenderError(
            "Edit plan has no keep segments; refusing to render an empty video"
        )

    _validate_keep_segments(edit_plan.keeps, edit_plan.source_duration)

    if os.path.exists(output_path):
        raise RenderError(
            f"Rendered output already exists and will not be overwritten: "
            f"{output_path}"
        )

    # --- FFmpeg availability -----------------------------------------------
    check_ffmpeg_available(ffmpeg_exe=ffmpeg_exe, ffprobe_exe=ffprobe_exe)

    expected_duration = float(edit_plan.kept_duration)
    if not math.isfinite(expected_duration) or expected_duration <= 0:
        raise RenderError(
            f"Invalid kept duration in edit plan: {expected_duration}"
        )

    # --- Destination directory ---------------------------------------------
    os.makedirs(output_dir, exist_ok=True)

    # Determine whether the source has an audio stream.
    try:
        has_audio = _has_audio_stream(ffprobe_exe, source_path)
    except (FFmpegNotFoundError, RuntimeError) as exc:
        raise RenderError(f"Could not probe source audio: {exc}") from exc

    keeps = list(edit_plan.keeps)
    filter_complex = _build_filter_complex(keeps, has_audio)

    # Temporary render file inside the destination output directory.
    fd, temp_path = tempfile.mkstemp(
        dir=output_dir, prefix=".render_tmp_", suffix=".mp4"
    )
    os.close(fd)
    # Remove the placeholder so FFmpeg creates the file fresh.
    os.remove(temp_path)

    cmd = _ffmpeg_command(
        ffmpeg_exe=ffmpeg_exe,
        source_path=source_path,
        filter_complex=filter_complex,
        output_path=temp_path,
        has_audio=has_audio,
        video_codec=video_codec,
        audio_codec=audio_codec,
        crf=crf,
        preset=preset,
    )

    logger.info("Rendering %d keep segment(s) from %s", len(keeps), source_path)
    logger.debug("FFmpeg command: %s", cmd)

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        _cleanup_file(temp_path)
        raise FFmpegNotFoundError(
            f"FFmpeg executable not found: {ffmpeg_exe}"
        ) from exc

    if result.returncode != 0:
        _cleanup_file(temp_path)
        stderr = result.stderr.strip() if result.stderr else ""
        raise RenderError(
            f"FFmpeg failed (exit code {result.returncode}) while rendering "
            f"{source_path}: {stderr or 'no error output'}"
        )

    # FFmpeg succeeded; validate the temporary render before promoting it.
    try:
        probe_data = _validate_rendered_output(
            ffprobe_exe, temp_path, expected_duration
        )
    except RenderError:
        _cleanup_file(temp_path)
        raise

    # Probe output stream info for the result report.
    streams = probe_data.get("streams", []) or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    has_video = len(video_streams) > 0
    has_output_audio = len(audio_streams) > 0
    video_codec_name = video_streams[0].get("codec_name") if video_streams else None
    audio_codec_name = audio_streams[0].get("codec_name") if audio_streams else None

    # Atomically promote the temporary render to the final filename.
    try:
        os.replace(temp_path, output_path)
    except OSError as exc:
        _cleanup_file(temp_path)
        raise RenderError(
            f"Failed to promote rendered output to {output_path}: {exc}"
        ) from exc
    temp_path = None  # successfully promoted; nothing left to clean up

    size = os.path.getsize(output_path)
    duration = _safe_float((probe_data.get("format") or {}).get("duration"))

    logger.info(
        "Render complete: %s (%.3fs, %d bytes)", output_path, duration or 0.0, size
    )

    return RenderResult(
        job_id=edit_plan.job_id,
        output_path=output_path,
        output_size_bytes=size,
        duration_seconds=duration if duration is not None else 0.0,
        has_video=has_video,
        has_audio=has_output_audio,
        video_codec=video_codec_name,
        audio_codec=audio_codec_name,
        kept_duration=expected_duration,
        keep_segments=[(seg.start, seg.end) for seg in keeps],
    )
