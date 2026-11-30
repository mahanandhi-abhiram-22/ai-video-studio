"""Preliminary editing suggestions module for AI Video Studio.

Combines transcript timestamps and silence detection results to produce
review suggestions such as long pauses worth reviewing.

IMPORTANT: These are AI-assisted suggestions, NOT confirmed edits.
- Nothing is automatically cut.
- Not every pause is bad.
- Breaths and emotional pauses are preserved.
- All suggestions are reversible and reviewable.
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class EditSuggestionsError(Exception):
    """Raised when edit suggestion generation fails."""
    pass


def validate_transcript_data(transcript_data: dict) -> tuple[bool, str | None]:
    """Validate transcript data structure.

    Returns (is_valid, error_message).
    """
    if not isinstance(transcript_data, dict):
        return False, "Transcript data must be a dictionary"

    # Check required fields
    if "segments" not in transcript_data:
        return False, "Transcript missing 'segments' field"

    segments = transcript_data.get("segments")
    if not isinstance(segments, list):
        return False, "Transcript 'segments' must be a list"

    # Validate each segment has required fields
    for i, seg in enumerate(segments):
        if not isinstance(seg, dict):
            return False, f"Segment {i} must be a dictionary"
        if "start" not in seg or "end" not in seg:
            return False, f"Segment {i} missing 'start' or 'end' timestamp"
        try:
            float(seg["start"])
            float(seg["end"])
        except (ValueError, TypeError):
            return False, f"Segment {i} has invalid timestamp values"

    return True, None


def validate_silence_data(silence_data: dict) -> tuple[bool, str | None]:
    """Validate silence data structure.

    Returns (is_valid, error_message).
    """
    if not isinstance(silence_data, dict):
        return False, "Silence data must be a dictionary"

    if "silence_intervals" not in silence_data:
        return False, "Silence data missing 'silence_intervals' field"

    intervals = silence_data.get("silence_intervals")
    if not isinstance(intervals, list):
        return False, "Silence 'silence_intervals' must be a list"

    for i, interval in enumerate(intervals):
        if not isinstance(interval, dict):
            return False, f"Silence interval {i} must be a dictionary"
        if "start" not in interval or "end" not in interval or "duration" not in interval:
            return False, f"Silence interval {i} missing required fields (start, end, duration)"
        try:
            float(interval["start"])
            float(interval["end"])
            float(interval["duration"])
        except (ValueError, TypeError):
            return False, f"Silence interval {i} has invalid timestamp values"

    return True, None


def generate_edit_suggestions(
    transcript_path: str | None = None,
    silence_path: str | None = None,
    transcript_data: dict | None = None,
    silence_data: dict | None = None,
    min_pause_duration: float = 1.5,
    max_suggestions_per_minute: int = 10,
) -> dict:
    """Generate preliminary editing suggestions from transcript and silence data.

    Args:
        transcript_path: Path to transcript.json (optional if transcript_data provided).
        silence_path: Path to silence.json (optional if silence_data provided).
        transcript_data: Loaded transcript dict (optional).
        silence_data: Loaded silence dict (optional).
        min_pause_duration: Minimum pause duration in seconds to suggest review.
        max_suggestions_per_minute: Maximum suggestions per minute of audio.

    Returns a dict with:
      - suggestions: List of suggestion dicts (type, start, end, duration, reason, confidence)
      - total_suggestions: Count
      - success: Boolean
      - error: Error message if failed
    """
    # Load transcript data if not provided
    if transcript_data is None and transcript_path is not None:
        if not os.path.exists(transcript_path):
            return {
                "suggestions": [],
                "total_suggestions": 0,
                "success": False,
                "error": f"Transcript file not found: {transcript_path}",
            }
        with open(transcript_path, "r", encoding="utf-8") as f:
            transcript_data = json.load(f)

    # Load silence data if not provided
    if silence_data is None and silence_path is not None:
        if not os.path.exists(silence_path):
            return {
                "suggestions": [],
                "total_suggestions": 0,
                "success": False,
                "error": f"Silence file not found: {silence_path}",
            }
        with open(silence_path, "r", encoding="utf-8") as f:
            silence_data = json.load(f)

    # Validate transcript data if provided
    if transcript_data is not None:
        valid, error = validate_transcript_data(transcript_data)
        if not valid:
            logger.warning("Invalid transcript data: %s", error)
            return {
                "suggestions": [],
                "total_suggestions": 0,
                "success": False,
                "error": f"Invalid transcript data: {error}",
            }

    # Validate silence data if provided
    if silence_data is not None:
        valid, error = validate_silence_data(silence_data)
        if not valid:
            logger.warning("Invalid silence data: %s", error)
            return {
                "suggestions": [],
                "total_suggestions": 0,
                "success": False,
                "error": f"Invalid silence data: {error}",
            }

    suggestions = []

    # Process silence intervals as potential pause suggestions
    silence_intervals = silence_data.get("silence_intervals", []) if silence_data else []

    for interval in silence_intervals:
        start = interval.get("start", 0)
        end = interval.get("end", 0)
        duration = interval.get("duration", 0)

        # Only suggest pauses longer than the threshold
        if duration >= min_pause_duration:
            suggestions.append({
                "type": "long_pause",
                "start": start,
                "end": end,
                "duration": duration,
                "reason": (
                    f"Silence of {duration:.1f}s detected between "
                    f"{start:.1f}s and {end:.1f}s. Consider reviewing "
                    f"if this pause should be kept or shortened."
                ),
                "confidence": "medium",
                "ai_assisted": True,
                "automated_cut": False,
            })

    # Process transcript segments to find gaps between speech
    segments = transcript_data.get("segments", []) if transcript_data else []

    for i in range(len(segments) - 1):
        current_end = segments[i].get("end", 0)
        next_start = segments[i + 1].get("start", 0)
        gap_duration = next_start - current_end

        if gap_duration >= min_pause_duration:
            # Check if this gap is already covered by a silence interval
            already_covered = False
            for interval in silence_intervals:
                if (interval.get("start", 0) <= current_end + 0.1 and
                    interval.get("end", 0) >= next_start - 0.1):
                    already_covered = True
                    break

            if not already_covered:
                suggestions.append({
                    "type": "speech_gap",
                    "start": current_end,
                    "end": next_start,
                    "duration": gap_duration,
                    "reason": (
                        f"Gap of {gap_duration:.1f}s between speech segments "
                        f"({current_end:.1f}s to {next_start:.1f}s). "
                        f"Review for natural pacing."
                    ),
                    "confidence": "low",
                    "ai_assisted": True,
                    "automated_cut": False,
                })

    # Sort suggestions by start time
    suggestions.sort(key=lambda s: s.get("start", 0))

    # Limit suggestions per minute of audio
    if transcript_data and transcript_data.get("duration"):
        duration_minutes = transcript_data["duration"] / 60.0
        max_allowed = int(duration_minutes * max_suggestions_per_minute)
        if max_allowed > 0 and len(suggestions) > max_allowed:
            logger.info(
                "Limiting suggestions from %d to %d (max per minute)",
                len(suggestions), max_allowed,
            )
            suggestions = suggestions[:max_allowed]

    result = {
        "suggestions": suggestions,
        "total_suggestions": len(suggestions),
        "success": True,
        "error": None,
        "min_pause_duration": min_pause_duration,
        "generated_at": datetime.now().isoformat(),
    }

    logger.info(
        "Generated %d editing suggestions",
        len(suggestions),
    )
    return result


def generate_suggestions_for_job(
    job_id: str,
    processing_dir: str,
    settings: dict,
) -> dict:
    """Generate edit suggestions for a pipeline job.

    Reads transcript and silence from PROCESSING/<job_id>/
    and saves suggestions to PROCESSING/<job_id>/edit_suggestions.json.

    Args:
        job_id: The job identifier.
        processing_dir: Path to the PROCESSING directory.
        settings: Pipeline settings dict.

    Returns a dict with suggestions info and status.
    """
    suggestions_cfg = settings.get("edit_suggestions", {})

    min_pause_duration = suggestions_cfg.get("min_pause_duration", 1.5)
    max_suggestions_per_minute = suggestions_cfg.get("max_suggestions_per_minute", 10)

    job_dir = os.path.join(processing_dir, job_id)
    transcript_path = os.path.join(job_dir, "transcript.json")
    silence_path = os.path.join(job_dir, "silence.json")
    suggestions_path = os.path.join(job_dir, "edit_suggestions.json")

    # Check if we have at least one of transcript or silence
    has_transcript = os.path.exists(transcript_path)
    has_silence = os.path.exists(silence_path)

    if not has_transcript and not has_silence:
        return {
            "success": False,
            "error": "Neither transcript nor silence data found",
            "output_path": None,
            "job_id": job_id,
        }

    try:
        # Load available data
        transcript_data = None
        silence_data = None

        if has_transcript:
            with open(transcript_path, "r", encoding="utf-8") as f:
                transcript_data = json.load(f)

        if has_silence:
            with open(silence_path, "r", encoding="utf-8") as f:
                silence_data = json.load(f)

        result = generate_edit_suggestions(
            transcript_data=transcript_data,
            silence_data=silence_data,
            min_pause_duration=min_pause_duration,
            max_suggestions_per_minute=max_suggestions_per_minute,
        )

        # Save suggestions to JSON
        suggestions_data = {
            "job_id": job_id,
            "suggestions": result.get("suggestions", []),
            "total_suggestions": result.get("total_suggestions", 0),
            "min_pause_duration": min_pause_duration,
            "max_suggestions_per_minute": max_suggestions_per_minute,
            "generated_at": result.get("generated_at"),
            "success": result.get("success", False),
            "error": result.get("error"),
            "ai_assisted": True,
            "automated_cut": False,
        }

        os.makedirs(job_dir, exist_ok=True)

        with open(suggestions_path, "w", encoding="utf-8") as f:
            json.dump(suggestions_data, f, indent=2, ensure_ascii=False)

        result["job_id"] = job_id
        result["output_path"] = suggestions_path
        result["suggestions_path"] = suggestions_path

        logger.info(
            "Edit suggestions saved to %s (%d suggestions)",
            suggestions_path, result.get("total_suggestions", 0),
        )
        return result

    except EditSuggestionsError as exc:
        logger.error("Edit suggestions failed for job %s: %s", job_id, exc)
        return {
            "success": False,
            "error": str(exc),
            "output_path": None,
            "job_id": job_id,
        }
    except (json.JSONDecodeError, OSError) as exc:
        logger.error("Failed to read transcript/silence for job %s: %s", job_id, exc)
        return {
            "success": False,
            "error": f"Failed to read analysis data: {exc}",
            "output_path": None,
            "job_id": job_id,
        }