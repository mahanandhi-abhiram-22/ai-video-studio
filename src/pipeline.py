"""Pipeline orchestrator for AI Video Studio.

Runs pipeline stages sequentially for each job, tracks progress
in SQLite, and supports resume by skipping completed stages.
"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

from db import (
    init_db,
    create_job,
    job_exists,
    get_job,
    update_job_status,
    update_job_paths,
    get_db_path,
    list_jobs,
)
from ingest import ingest_video, is_duplicate_by_hash
from metadata import extract_metadata_file, FFmpegNotFoundError
from audio import extract_audio_from_job, FFmpegNotFoundError as AudioFFmpegError
from transcription import transcribe_audio_for_job
from silence_detection import detect_silence_for_job
from edit_suggestions import generate_suggestions_for_job
from edl import (
    build_edl_document,
    edl_document_to_dict,
    save_edl,
    validate_edl_document,
    load_edl,
    merge_edl_documents,
)
from editing_intelligence import analyze_editing_intelligence

logger = logging.getLogger(__name__)


def get_project_root() -> Path:
    """Return the absolute path to the project root directory.

    The project root is the directory containing main.py and src/.
    This ensures paths work regardless of the current working directory.
    """
    # __file__ is src/pipeline.py, so parent.parent is the project root
    return Path(__file__).resolve().parent.parent


def resolve_path(relative_or_absolute: str) -> str:
    """Resolve a path relative to the project root if it is relative.

    Absolute paths are returned unchanged. Relative paths are joined
    with the project root directory.
    """
    p = Path(relative_or_absolute)
    if p.is_absolute():
        return str(p)
    return str(get_project_root() / p)


def load_settings(config_dir: str = "CONFIG") -> dict:
    """Load pipeline settings from CONFIG/settings.yaml.

    Returns a dict of settings. Falls back to defaults if YAML is unavailable.
    All relative paths in settings are resolved against the project root.
    """
    defaults = {
        "paths": {
            "input_dir": "X_RAW",
            "processing_dir": "PROCESSING",
            "output_dir": "Y_FINAL",
            "logs_dir": "LOGS",
            "config_dir": "CONFIG",
            "db_path": "CONFIG/jobs.db",
        },
        "ffmpeg": {
            "ffmpeg_exe": "ffmpeg",
            "ffprobe_exe": "ffprobe",
        },
    }

    # Resolve config_dir relative to project root
    resolved_config_dir = resolve_path(config_dir)
    settings_path = os.path.join(resolved_config_dir, "settings.yaml")
    if yaml is not None and os.path.exists(settings_path):
        with open(settings_path, "r", encoding="utf-8") as f:
            user_settings = yaml.safe_load(f) or {}
        # Deep merge user settings over defaults
        merged = _deep_merge(defaults, user_settings)
        # Resolve all path values relative to project root
        if "paths" in merged:
            for key in merged["paths"]:
                if isinstance(merged["paths"][key], str):
                    merged["paths"][key] = resolve_path(merged["paths"][key])
        return merged
    elif os.path.exists(settings_path):
        logger.warning("PyYAML not installed; using default settings")
        # Resolve default paths too
        if "paths" in defaults:
            for key in defaults["paths"]:
                if isinstance(defaults["paths"][key], str):
                    defaults["paths"][key] = resolve_path(defaults["paths"][key])
        return defaults
    else:
        logger.warning("settings.yaml not found; using default settings")
        # Resolve default paths too
        if "paths" in defaults:
            for key in defaults["paths"]:
                if isinstance(defaults["paths"][key], str):
                    defaults["paths"][key] = resolve_path(defaults["paths"][key])
        return defaults


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def generate_job_id(source_path: str, source_hash: str) -> str:
    """Generate a unique job ID from filename and hash prefix."""
    source_name = Path(source_path).stem
    return f"{source_name}_{source_hash[:12]}"


def run_stage_ingest(job: dict, settings: dict, db_path: str) -> dict:
    """Run the ingest stage for a job.

    Returns the updated job dict.
    """
    paths = settings["paths"]
    input_dir = paths["input_dir"]
    processing_dir = paths["processing_dir"]

    source_path = job["source_path"]

    # Ingest: hash, duplicate check, copy
    result = ingest_video(source_path, processing_dir, db_path)

    if result["error"]:
        update_job_status(db_path, job["job_id"], "failed",
                          current_stage="ingest",
                          error_message=result["error"])
        raise RuntimeError(f"Ingest failed: {result['error']}")

    if result["is_duplicate"]:
        # Job already exists; mark as skipped/complete for ingest
        update_job_status(db_path, job["job_id"], "skipped_duplicate",
                          current_stage="ingest")
        logger.info("Job %s is a duplicate of %s", job["job_id"],
                    result["existing_job_id"])
        return job

    # Create/update job record
    if not job_exists(db_path, job["job_id"]):
        create_job(db_path, job["job_id"], result["source_path"],
                   result["source_hash"])

    update_job_status(db_path, job["job_id"], "running",
                      current_stage="ingest")
    logger.info("Ingest complete for job %s", job["job_id"])
    return job


def run_stage_metadata(job: dict, settings: dict, db_path: str) -> dict:
    """Run the metadata extraction stage for a job.

    Returns the updated job dict.
    """
    paths = settings["paths"]
    ffmpeg_cfg = settings["ffmpeg"]
    processing_dir = paths["processing_dir"]

    job_id = job["job_id"]
    working_copy = os.path.join(processing_dir, job_id, "input.mp4")

    if not os.path.exists(working_copy):
        error_msg = f"Working copy not found: {working_copy}"
        update_job_status(db_path, job_id, "failed",
                          current_stage="metadata",
                          error_message=error_msg)
        raise RuntimeError(error_msg)

    metadata_output = os.path.join(processing_dir, job_id, "metadata.json")

    try:
        metadata = extract_metadata_file(
            input_path=working_copy,
            ffprobe_exe=ffmpeg_cfg["ffprobe_exe"],
            output_path=metadata_output,
        )
    except FFmpegNotFoundError as exc:
        update_job_status(db_path, job_id, "failed",
                          current_stage="metadata",
                          error_message=str(exc))
        raise
    except RuntimeError as exc:
        update_job_status(db_path, job_id, "failed",
                          current_stage="metadata",
                          error_message=str(exc))
        raise

    update_job_paths(db_path, job_id, metadata_path=metadata_output)
    update_job_status(db_path, job_id, "completed",
                      current_stage="metadata")
    logger.info("Metadata complete for job %s", job_id)
    return job


def run_stage_audio_extraction(job: dict, settings: dict, db_path: str) -> dict:
    """Run the audio extraction stage for a job.

    Extracts audio from the working copy for transcription.
    Handles videos without audio streams gracefully.
    """
    paths = settings["paths"]
    processing_dir = paths["processing_dir"]

    job_id = job["job_id"]
    working_copy = os.path.join(processing_dir, job_id, "input.mp4")

    if not os.path.exists(working_copy):
        error_msg = f"Working copy not found: {working_copy}"
        update_job_status(db_path, job_id, "failed",
                          current_stage="audio_extraction",
                          error_message=error_msg)
        raise RuntimeError(error_msg)

    # Load metadata to check for audio stream
    metadata_path = os.path.join(processing_dir, job_id, "metadata.json")
    metadata = None
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read metadata for job %s: %s", job_id, exc)

    result = extract_audio_from_job(
        job_id=job_id,
        processing_dir=processing_dir,
        settings=settings,
        metadata=metadata,
    )

    if not result.get("success"):
        error_msg = result.get("error", "Audio extraction failed")
        if result.get("no_audio_stream"):
            # No audio stream — mark as skipped with reason
            update_job_paths(db_path, job_id, transcript_path=None)
            update_job_status(db_path, job_id, "skipped",
                              current_stage="audio_extraction")
            logger.info("Job %s: no audio stream, skipping transcription",
                        job_id)
            return job
        update_job_status(db_path, job_id, "failed",
                          current_stage="audio_extraction",
                          error_message=error_msg)
        raise RuntimeError(f"Audio extraction failed: {error_msg}")

    update_job_paths(db_path, job_id, transcript_path=None)
    update_job_status(db_path, job_id, "completed",
                      current_stage="audio_extraction")
    logger.info("Audio extraction complete for job %s", job_id)
    return job


def run_stage_transcription(job: dict, settings: dict, db_path: str) -> dict:
    """Run the transcription stage for a job.

    Transcribes extracted audio using Faster-Whisper locally.
    If faster-whisper is not installed, transcription is skipped gracefully
    (not treated as a failure) so the pipeline can continue.
    """
    from transcription import FasterWhisperNotAvailableError, TranscriptionError

    paths = settings["paths"]
    processing_dir = paths["processing_dir"]

    job_id = job["job_id"]
    audio_path = os.path.join(processing_dir, job_id, "audio.wav")

    if not os.path.exists(audio_path):
        error_msg = f"Audio file not found for transcription: {audio_path}"
        update_job_status(db_path, job_id, "failed",
                          current_stage="transcription",
                          error_message=error_msg)
        raise RuntimeError(error_msg)

    try:
        result = transcribe_audio_for_job(
            job_id=job_id,
            processing_dir=processing_dir,
            settings=settings,
        )
    except FasterWhisperNotAvailableError as exc:
        # faster-whisper not installed — skip transcription gracefully
        logger.warning("Transcription skipped for job %s: %s", job_id, exc)
        update_job_status(db_path, job_id, "skipped",
                          current_stage="transcription")
        return job
    except TranscriptionError as exc:
        error_msg = str(exc)
        update_job_status(db_path, job_id, "failed",
                          current_stage="transcription",
                          error_message=error_msg)
        raise RuntimeError(f"Transcription failed: {error_msg}")

    if not result.get("success"):
        error_msg = result.get("error", "Transcription failed")
        # Check for missing dependency using exception type from result
        if isinstance(result.get("error"), str) and "not installed" in result["error"].lower():
            logger.warning("Transcription skipped for job %s: %s", job_id, error_msg)
            update_job_status(db_path, job_id, "skipped",
                              current_stage="transcription")
            return job
        update_job_status(db_path, job_id, "failed",
                          current_stage="transcription",
                          error_message=error_msg)
        raise RuntimeError(f"Transcription failed: {error_msg}")

    transcript_path = result.get("output_path") or result.get("transcript_path")
    if transcript_path:
        update_job_paths(db_path, job_id, transcript_path=transcript_path)
    update_job_status(db_path, job_id, "completed",
                      current_stage="transcription")
    logger.info("Transcription complete for job %s", job_id)
    return job


def run_stage_silence_analysis(job: dict, settings: dict, db_path: str) -> dict:
    """Run the silence analysis stage for a job.

    Detects silent intervals in the extracted audio using FFmpeg.
    """
    paths = settings["paths"]
    processing_dir = paths["processing_dir"]

    job_id = job["job_id"]
    audio_path = os.path.join(processing_dir, job_id, "audio.wav")

    if not os.path.exists(audio_path):
        error_msg = f"Audio file not found for silence analysis: {audio_path}"
        update_job_status(db_path, job_id, "failed",
                          current_stage="silence_analysis",
                          error_message=error_msg)
        raise RuntimeError(error_msg)

    result = detect_silence_for_job(
        job_id=job_id,
        processing_dir=processing_dir,
        settings=settings,
    )

    if not result.get("success"):
        error_msg = result.get("error", "Silence detection failed")
        update_job_status(db_path, job_id, "failed",
                          current_stage="silence_analysis",
                          error_message=error_msg)
        raise RuntimeError(f"Silence detection failed: {error_msg}")

    silence_path = result.get("output_path") or result.get("silence_path")
    # silence_path is not in the jobs table schema, but we log it
    update_job_status(db_path, job_id, "completed",
                      current_stage="silence_analysis")
    logger.info("Silence analysis complete for job %s", job_id)
    return job


def run_stage_edit_suggestions(job: dict, settings: dict, db_path: str) -> dict:
    """Run the edit suggestions stage for a job.

    Combines transcript and silence data to generate review suggestions.
    Does NOT make any cuts — suggestions are for human review only.
    """
    paths = settings["paths"]
    processing_dir = paths["processing_dir"]

    job_id = job["job_id"]
    transcript_path = os.path.join(processing_dir, job_id, "transcript.json")
    silence_path = os.path.join(processing_dir, job_id, "silence.json")

    if not os.path.exists(transcript_path) and not os.path.exists(silence_path):
        error_msg = "No transcript or silence data available for suggestions"
        update_job_status(db_path, job_id, "failed",
                          current_stage="edit_suggestions",
                          error_message=error_msg)
        raise RuntimeError(error_msg)

    result = generate_suggestions_for_job(
        job_id=job_id,
        processing_dir=processing_dir,
        settings=settings,
    )

    if not result.get("success"):
        error_msg = result.get("error", "Edit suggestions failed")
        update_job_status(db_path, job_id, "failed",
                          current_stage="edit_suggestions",
                          error_message=error_msg)
        raise RuntimeError(f"Edit suggestions failed: {error_msg}")

    update_job_status(db_path, job_id, "completed",
                      current_stage="edit_suggestions")
    logger.info("Edit suggestions complete for job %s", job_id)
    return job


def run_stage_edl_generation(job: dict, settings: dict, db_path: str) -> dict:
    """Run the EDL generation stage for a job.

    Uses Phase 3.1 editing intelligence to analyze transcript and silence data,
    converts recommendations to EDL format, validates, and saves the EDL document.
    Does NOT make any cuts — EDL is a planning document for human review only.
    """
    paths = settings["paths"]
    processing_dir = paths["processing_dir"]

    job_id = job["job_id"]
    job_dir = os.path.join(processing_dir, job_id)
    transcript_path = os.path.join(job_dir, "transcript.json")
    silence_path = os.path.join(job_dir, "silence.json")
    metadata_path = os.path.join(job_dir, "metadata.json")

    # Check if we have at least transcript or silence data
    has_transcript = os.path.exists(transcript_path)
    has_silence = os.path.exists(silence_path)

    if not has_transcript and not has_silence:
        # No data to analyze - skip EDL generation gracefully
        logger.info("Job %s: no transcript or silence data, skipping EDL generation", job_id)
        update_job_status(db_path, job_id, "skipped",
                          current_stage="edl_generation")
        return job

    # Load transcript data if available
    transcript_data = None
    if has_transcript:
        try:
            with open(transcript_path, "r", encoding="utf-8") as f:
                transcript_data = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read transcript for job %s: %s", job_id, exc)
            transcript_data = None

    # Load silence data if available
    silence_data = None
    if has_silence:
        try:
            with open(silence_path, "r", encoding="utf-8") as f:
                silence_data = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read silence data for job %s: %s", job_id, exc)
            silence_data = None

    # Load source duration from metadata
    source_duration = 0.0
    source_video = job.get("source_path", "")
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
                duration = metadata.get("duration")
                if duration and isinstance(duration, (int, float)):
                    source_duration = float(duration)
        except (json.JSONDecodeError, OSError, TypeError) as exc:
            logger.warning("Could not read metadata for job %s: %s", job_id, exc)

    if source_duration <= 0:
        error_msg = "Unable to determine source duration for EDL"
        update_job_status(db_path, job_id, "failed",
                          current_stage="edl_generation",
                          error_message=error_msg)
        raise RuntimeError(error_msg)

    try:
        # Run Phase 3.1 editing intelligence analysis
        analysis_result = analyze_editing_intelligence(
            transcript=transcript_data,
            silence=silence_data,
            settings=settings,
            job_id=job_id,
        )

        recommendations = analysis_result.get("recommendations", [])

        # Build EDL document from recommendations
        edl_doc = build_edl_document(
            job_id=job_id,
            source_video=source_video,
            source_duration=source_duration,
            recommendations=recommendations,
        )

        # Preserve human review decisions from an existing EDL, if present
        edl_path_existing = os.path.join(job_dir, "edl.json")
        if os.path.exists(edl_path_existing):
            try:
                existing_edl = load_edl(job_dir)
                edl_doc = merge_edl_documents(existing_edl, edl_doc)
            except Exception as exc:
                logger.error("Could not load or merge existing EDL for job %s: %s", job_id, exc)
                update_job_status(db_path, job_id, "failed",
                                  current_stage="edl_generation",
                                  error_message=f"EDL merge failed: {exc}")
                raise RuntimeError(f"EDL merge failed: {exc}")

        # Validate EDL before saving
        edl_dict = edl_document_to_dict(edl_doc)
        valid, error = validate_edl_document(edl_dict)
        if not valid:
            error_msg = f"EDL validation failed: {error}"
            logger.error("EDL validation failed for job %s: %s", job_id, error)
            update_job_status(db_path, job_id, "failed",
                              current_stage="edl_generation",
                              error_message=error_msg)
            raise RuntimeError(error_msg)

        # Save EDL atomically to job directory
        edl_path = save_edl(edl_doc, job_dir)
        logger.info("EDL saved to %s (%d recommendations)", edl_path, len(recommendations))

        update_job_status(db_path, job_id, "completed",
                          current_stage="edl_generation")
        return job

    except RuntimeError:
        # Re-raise pipeline errors
        raise
    except Exception as exc:
        error_msg = f"EDL generation failed: {exc}"
        logger.error("EDL generation error for job %s: %s", job_id, exc)
        update_job_status(db_path, job_id, "failed",
                          current_stage="edl_generation",
                          error_message=error_msg)
        raise RuntimeError(error_msg)


def run_stage_analysis_report(job: dict, settings: dict, db_path: str) -> dict:
    """Run the analysis report stage for a job.

    Combines metadata, transcription, silence, and suggestions into
    a comprehensive analysis.json report.
    """
    import json as _json

    paths = settings["paths"]
    processing_dir = paths["processing_dir"]

    job_id = job["job_id"]
    job_dir = os.path.join(processing_dir, job_id)

    # Collect all available data
    report = {
        "job_id": job_id,
        "analysis_timestamp": datetime.now().isoformat(),
        "source_filename": job.get("source_path", ""),
        "stages": {},
        "warnings": [],
        "errors": [],
        "overall_status": "completed",
    }

    # Video metadata
    metadata_path = os.path.join(job_dir, "metadata.json")
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                report["video_metadata"] = _json.load(f)
                report["stages"]["metadata"] = "completed"
        except (_json.JSONDecodeError, OSError) as exc:
            report["stages"]["metadata"] = "error"
            report["warnings"].append(f"Could not read metadata: {exc}")
    else:
        report["video_metadata"] = None
        report["stages"]["metadata"] = "missing"
        report["warnings"].append("Metadata not available")

    # Transcription info
    transcript_path = os.path.join(job_dir, "transcript.json")
    audio_path = os.path.join(job_dir, "audio.wav")
    metadata_path = os.path.join(job_dir, "metadata.json")
    if os.path.exists(transcript_path):
        try:
            with open(transcript_path, "r", encoding="utf-8") as f:
                transcript = _json.load(f)
                report["transcription"] = {
                    "language": transcript.get("language"),
                    "language_probability": transcript.get("language_probability"),
                    "segment_count": transcript.get("segment_count"),
                    "word_count": transcript.get("word_count"),
                    "duration": transcript.get("duration"),
                    "model": transcript.get("model"),
                    "success": transcript.get("success", False),
                }
                if transcript.get("success", False):
                    report["stages"]["transcription"] = "completed"
                else:
                    report["stages"]["transcription"] = "failed"
                    report["errors"].append(
                        f"Transcription failed: {transcript.get('error')}"
                    )
        except (_json.JSONDecodeError, OSError) as exc:
            report["stages"]["transcription"] = "error"
            report["warnings"].append(f"Could not read transcript: {exc}")
    else:
        # No transcript file - determine why
        if os.path.exists(audio_path):
            # Audio exists but no transcript = transcription was skipped
            report["transcription"] = None
            report["stages"]["transcription"] = "skipped"
            report["warnings"].append("Transcription skipped: dependency unavailable or no audio stream")
        else:
            # No audio file - check if video had audio stream
            has_audio_stream = False
            if os.path.exists(metadata_path):
                try:
                    with open(metadata_path, "r", encoding="utf-8") as f:
                        metadata = _json.load(f)
                        has_audio_stream = bool(metadata.get("audio_codec"))
                except (_json.JSONDecodeError, OSError):
                    pass

            if has_audio_stream:
                # Audio extraction failed, so transcription couldn't run
                report["transcription"] = None
                report["stages"]["transcription"] = "failed"
                report["errors"].append("Transcription failed: audio extraction failed")
            else:
                # No audio stream in source video
                report["transcription"] = None
                report["stages"]["transcription"] = "skipped"
                report["warnings"].append("Transcription skipped: no audio stream in source video")

    # Silence info
    silence_path = os.path.join(job_dir, "silence.json")
    if os.path.exists(silence_path):
        try:
            with open(silence_path, "r", encoding="utf-8") as f:
                silence = _json.load(f)
                report["silence"] = {
                    "silence_count": silence.get("silence_count", 0),
                    "total_silence_duration": silence.get("total_silence_duration", 0),
                    "noise_threshold": silence.get("noise_threshold"),
                    "min_silence_duration": silence.get("min_silence_duration"),
                    "success": silence.get("success", False),
                }
                report["stages"]["silence_analysis"] = "completed"
        except (_json.JSONDecodeError, OSError) as exc:
            report["stages"]["silence_analysis"] = "error"
            report["warnings"].append(f"Could not read silence data: {exc}")
    else:
        report["silence"] = None
        report["stages"]["silence_analysis"] = "missing"
        report["warnings"].append("Silence analysis not available")

    # Edit suggestions
    suggestions_path = os.path.join(job_dir, "edit_suggestions.json")
    if os.path.exists(suggestions_path):
        try:
            with open(suggestions_path, "r", encoding="utf-8") as f:
                suggestions = _json.load(f)
                report["edit_suggestions"] = {
                    "total_suggestions": suggestions.get("total_suggestions", 0),
                    "suggestions": suggestions.get("suggestions", []),
                    "min_pause_duration": suggestions.get("min_pause_duration"),
                    "ai_assisted": suggestions.get("ai_assisted", True),
                    "automated_cut": suggestions.get("automated_cut", False),
                }
                report["stages"]["edit_suggestions"] = "completed"
        except (_json.JSONDecodeError, OSError) as exc:
            report["stages"]["edit_suggestions"] = "error"
            report["warnings"].append(f"Could not read suggestions: {exc}")
    else:
        report["edit_suggestions"] = None
        report["stages"]["edit_suggestions"] = "missing"
        report["warnings"].append("Edit suggestions not available")

    # Audio extraction info
    audio_path = os.path.join(job_dir, "audio.wav")
    metadata_path = os.path.join(job_dir, "metadata.json")
    if os.path.exists(audio_path):
        report["audio_extraction"] = {
            "audio_file": os.path.abspath(audio_path),
            "size_bytes": os.path.getsize(audio_path),
            "success": True,
        }
        report["stages"]["audio_extraction"] = "completed"
    else:
        # No audio file - check if video had audio stream
        has_audio_stream = False
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, "r", encoding="utf-8") as f:
                    metadata = _json.load(f)
                    has_audio_stream = bool(metadata.get("audio_codec"))
            except (_json.JSONDecodeError, OSError):
                pass

        if has_audio_stream:
            # Audio extraction was attempted but failed
            report["audio_extraction"] = None
            report["stages"]["audio_extraction"] = "failed"
            report["errors"].append("Audio extraction failed")
        else:
            # No audio stream in source video
            report["audio_extraction"] = None
            report["stages"]["audio_extraction"] = "skipped"
            report["warnings"].append("Audio extraction skipped: no audio stream in source video")

    # Determine overall status
    failed_stages = [s for s, v in report["stages"].items() if v == "failed"]
    error_stages = [s for s, v in report["stages"].items() if v == "error"]

    if failed_stages:
        report["overall_status"] = "failed"
        report["errors"].append(
            f"Critical stages failed: {', '.join(failed_stages)}"
        )
    elif error_stages:
        report["overall_status"] = "completed_with_warnings"
        report["errors"].append(
            f"Stages with errors: {', '.join(error_stages)}"
        )
    elif any(v == "skipped" for v in report["stages"].values()):
        # Some stages were skipped but no failures
        report["overall_status"] = "completed_with_warnings"

    # Save analysis report
    analysis_path = os.path.join(job_dir, "analysis.json")
    os.makedirs(job_dir, exist_ok=True)

    with open(analysis_path, "w", encoding="utf-8") as f:
        _json.dump(report, f, indent=2, ensure_ascii=False)

    update_job_paths(db_path, job_id, output_path=analysis_path)

    # Update job status based on overall result
    if report["overall_status"] == "failed":
        update_job_status(db_path, job_id, "failed",
                          current_stage="analysis_report",
                          error_message="; ".join(report["errors"]))
    else:
        update_job_status(db_path, job_id, "completed",
                          current_stage="analysis_report")

    logger.info(
        "Analysis report saved to %s (status: %s)",
        analysis_path, report["overall_status"],
    )
    return job


def _recover_failed_job(db_path: str, job_id: str) -> None:
    """Reset a failed or interrupted job so it can be re-processed.

    Sets status to 'pending' and stage to 'ingest', clearing any
    error message so the job starts fresh.
    """
    update_job_status(
        db_path,
        job_id,
        status="pending",
        current_stage="ingest",
        error_message=None,
        clear_error=True,
    )
    logger.info("Recovered job %s for re-processing", job_id)


def run_pipeline(source_path: str, settings: dict, db_path: str) -> dict:
    """Run the full pipeline for a single video file.

    Stages: ingest → metadata → audio_extraction → transcription
            → silence_analysis → edit_suggestions → edl_generation → analysis_report

    Returns the final job record.
    """
    paths = settings["paths"]

    # Step 1: Compute hash and generate job_id BEFORE calling ingest_video.
    # This lets us check job existence first (for recovery) before checking
    # hash duplicates (for true duplicate files).
    try:
        from ingest import compute_file_hash
        source_hash = compute_file_hash(source_path)
    except OSError as exc:
        logger.error("Failed to read source file: %s", exc)
        return {"error": str(exc), "job_id": None}

    job_id = generate_job_id(source_path, source_hash)

    # Step 2: Check if job already exists (recovery scenario).
    # Check job existence BEFORE hash duplicate so that a completed job
    # is skipped based on its status, not re-detected as a hash duplicate.
    existing_job = get_job(db_path, job_id)
    if existing_job is not None:
        existing_status = existing_job["status"]
        if existing_status in ("completed", "skipped_duplicate"):
            logger.info("Job %s already %s, skipping", job_id, existing_status)
            return {
                "job_id": job_id,
                "status": existing_status,
                "current_stage": existing_job["current_stage"],
                "metadata_path": existing_job["metadata_path"],
                "working_copy": os.path.join(paths["processing_dir"], job_id,
                                             "input.mp4"),
            }
        # Job exists but is failed, pending, or running (interrupted)
        # Recover it for re-processing
        _recover_failed_job(db_path, job_id)
    else:
        # Step 3: Check for hash duplicate (different file with same hash)
        # before creating a new job.
        existing_by_hash = is_duplicate_by_hash(db_path, source_hash)
        if existing_by_hash:
            logger.info("Duplicate detected: %s already processed as %s",
                        source_path, existing_by_hash)
            return {
                "job_id": existing_by_hash,
                "is_duplicate": True,
                "status": "skipped_duplicate",
            }

        # Step 4: Ingest (copy to processing directory)
        ingest_result = ingest_video(source_path, paths["processing_dir"], db_path)
        if ingest_result["error"]:
            logger.error("Ingest error: %s", ingest_result["error"])
            return {"error": ingest_result["error"], "job_id": None}

        # ingest_video should not find a duplicate here since we already checked,
        # but handle it defensively
        if ingest_result["is_duplicate"]:
            logger.info("Duplicate detected: %s -> existing job %s",
                        source_path, ingest_result["existing_job_id"])
            return {
                "job_id": ingest_result["existing_job_id"],
                "is_duplicate": True,
                "status": "skipped_duplicate",
            }

    # Step 5: Create new job record (only if not existing)
    if not job_exists(db_path, job_id):
        create_job(db_path, job_id, source_path, source_hash)

    # Mark as running at ingest stage
    update_job_status(db_path, job_id, "running", current_stage="ingest")

    # Step 6: Metadata
    job = get_job(db_path, job_id)
    job = run_stage_metadata(job, settings, db_path)

    # Step 7: Audio Extraction
    job = get_job(db_path, job_id)
    job = run_stage_audio_extraction(job, settings, db_path)

    # Step 8: Transcription (only if audio was extracted)
    job = get_job(db_path, job_id)
    audio_path = os.path.join(paths["processing_dir"], job_id, "audio.wav")
    if os.path.exists(audio_path):
        job = run_stage_transcription(job, settings, db_path)

    # Step 9: Silence Analysis (only if audio exists)
    job = get_job(db_path, job_id)
    if os.path.exists(audio_path):
        job = run_stage_silence_analysis(job, settings, db_path)

    # Step 10: Edit Suggestions (if transcript or silence available)
    job = get_job(db_path, job_id)
    transcript_path = os.path.join(paths["processing_dir"], job_id, "transcript.json")
    silence_path = os.path.join(paths["processing_dir"], job_id, "silence.json")
    if os.path.exists(transcript_path) or os.path.exists(silence_path):
        job = run_stage_edit_suggestions(job, settings, db_path)

    # Step 11: EDL Generation (if transcript or silence available)
    job = get_job(db_path, job_id)
    if os.path.exists(transcript_path) or os.path.exists(silence_path):
        job = run_stage_edl_generation(job, settings, db_path)

    # Step 12: Analysis Report
    job = get_job(db_path, job_id)
    job = run_stage_analysis_report(job, settings, db_path)

    # Return final job record
    final_job = get_job(db_path, job_id)
    return {
        "job_id": job_id,
        "status": final_job["status"],
        "current_stage": final_job["current_stage"],
        "metadata_path": final_job["metadata_path"],
        "transcript_path": final_job.get("transcript_path"),
        "working_copy": os.path.join(paths["processing_dir"], job_id,
                                     "input.mp4"),
    }


def run_all_pending(settings: dict, db_path: str) -> list[dict]:
    """Scan X_RAW and run the pipeline for all new videos.

    Skips duplicates and already-completed jobs.
    If one video fails, the error is recorded and processing continues
    with the next video.
    """
    paths = settings["paths"]
    input_dir = resolve_path(paths["input_dir"])

    from ingest import scan_input_dir, compute_file_hash

    video_files = scan_input_dir(input_dir)
    results = []

    for video_path in video_files:
        # Compute hash to check for existing job
        source_hash = compute_file_hash(video_path)
        job_id = generate_job_id(video_path, source_hash)

        if job_exists(db_path, job_id):
            existing = get_job(db_path, job_id)
            if existing["status"] in ("completed", "skipped_duplicate"):
                logger.info("Skipping already completed job: %s", job_id)
                results.append({"job_id": job_id, "skipped": True})
                continue

        try:
            result = run_pipeline(video_path, settings, db_path)
            results.append(result)
        except Exception as exc:
            # Mark the job as failed but continue with the next video
            logger.error("Pipeline failed for %s: %s", video_path, exc)
            # Try to mark the job as failed in the database
            try:
                update_job_status(
                    db_path,
                    job_id,
                    status="failed",
                    current_stage="unknown",
                    error_message=str(exc),
                )
            except Exception as db_exc:
                logger.error("Failed to record job failure in database: %s",
                             db_exc)
            results.append({
                "job_id": job_id,
                "error": str(exc),
                "status": "failed",
            })

    return results


def get_pipeline_status(db_path: str) -> list[dict]:
    """Return status of all jobs for display."""
    return list_jobs(db_path)