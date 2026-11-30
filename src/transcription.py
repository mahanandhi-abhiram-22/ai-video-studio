"""Local speech transcription module for AI Video Studio.

Uses Faster-Whisper for local, offline speech-to-text transcription.

No cloud APIs, no API keys, no paid services. All processing happens
on your Windows computer locally.
"""

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# Try to import faster-whisper. It may not be installed on all systems.
# We handle this gracefully with a clear error when transcription is actually needed.
try:
    from faster_whisper import WhisperModel
    _FASTER_WHISPER_AVAILABLE = True
except ImportError:
    _FASTER_WHISPER_AVAILABLE = False
    WhisperModel = None  # type: ignore


class TranscriptionError(Exception):
    """Raised when transcription fails."""
    pass


class FasterWhisperNotAvailableError(Exception):
    """Raised when faster-whisper is not installed."""
    pass


def check_faster_whisper_available() -> None:
    """Verify faster-whisper is installed.

    Raises FasterWhisperNotAvailableError with a clear message if missing.
    """
    if not _FASTER_WHISPER_AVAILABLE:
        msg = (
            "faster-whisper is not installed. "
            "Install it with: pip install faster-whisper "
            "This is required for local speech transcription."
        )
        logger.error(msg)
        raise FasterWhisperNotAvailableError(msg)


def load_whisper_model(
    model_name: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
) -> object:
    """Load a Faster-Whisper model for local transcription.

    Args:
        model_name: Model size (tiny, base, small, medium, large-v2, large-v3).
                    "base" is a good default for beginners.
        device: "cpu" for CPU inference, "cuda" for NVIDIA GPU.
        compute_type: "int8" for CPU (fast, lower RAM), "float16" for GPU.

    Returns a loaded WhisperModel instance.

    Raises:
        FasterWhisperNotAvailableError: If faster-whisper is not installed.
        TranscriptionError: If model loading fails.
    """
    check_faster_whisper_available()

    logger.info(
        "Loading Faster-Whisper model: %s (device=%s, compute_type=%s)",
        model_name, device, compute_type,
    )

    try:
        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
        )
        logger.info("Faster-Whisper model loaded successfully")
        return model
    except Exception as exc:
        logger.error("Failed to load Faster-Whisper model: %s", exc)
        raise TranscriptionError(f"Model loading failed: {exc}") from exc


def transcribe_audio(
    audio_path: str,
    model_name: str = "base",
    language: str | None = None,
    device: str = "cpu",
    compute_type: str = "int8",
    vad_filter: bool = True,
) -> dict:
    """Transcribe an audio file locally using Faster-Whisper.

    Args:
        audio_path: Path to the audio file (WAV format).
        model_name: Whisper model size to use.
        language: Language code (e.g. "en") or None for auto-detection.
        device: "cpu" or "cuda".
        compute_type: "int8" for CPU, "float16" for GPU.
        vad_filter: Use voice activity detection to skip silent parts.

    Returns a dict with:
      - job_id: None (set by caller)
      - source_audio: Path to audio file
      - model: Model name used
      - device: Device used
      - language: Detected language code
      - language_probability: Confidence in language detection (if available)
      - duration: Audio duration in seconds
      - segments: List of segment dicts with start, end, text, words
      - word_count: Total number of words transcribed
      - segment_count: Total number of segments
      - success: Boolean
      - error: Error message if failed

    Raises:
        FasterWhisperNotAvailableError: If faster-whisper is not installed.
        TranscriptionError: If transcription fails.
    """
    check_faster_whisper_available()

    if not os.path.exists(audio_path):
        raise TranscriptionError(f"Audio file not found: {audio_path}")

    logger.info("Starting transcription of %s", audio_path)
    logger.info("Model: %s, Device: %s, Language: %s or auto-detect",
                model_name, device, language or "auto")

    try:
        model = load_whisper_model(
            model_name=model_name,
            device=device,
            compute_type=compute_type,
        )

        # Run transcription
        segments_iterator, info = model.transcribe(
            audio_path,
            language=language,
            vad_filter=vad_filter,
            word_timestamps=True,
        )

        # Collect segments (iterate without loading all into RAM at once)
        segments = []
        word_count = 0

        for segment in segments_iterator:
            segment_dict = {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip(),
                "words": [],
            }

            # Word-level timestamps if available
            if hasattr(segment, "words") and segment.words:
                for word in segment.words:
                    word_dict = {
                        "word": word.word,
                        "start": word.start,
                        "end": word.end,
                    }
                    # Confidence may or may not be available
                    if hasattr(word, "probability") and word.probability is not None:
                        word_dict["confidence"] = word.probability
                    segment_dict["words"].append(word_dict)
                    word_count += 1

            segments.append(segment_dict)

        # Language info from Whisper
        detected_language = getattr(info, "language", None)
        language_probability = getattr(info, "language_probability", None)
        duration = getattr(info, "duration", None)

        result = {
            "source_audio": os.path.abspath(audio_path),
            "model": model_name,
            "device": device,
            "language": detected_language,
            "language_probability": language_probability,
            "duration": duration,
            "segments": segments,
            "word_count": word_count,
            "segment_count": len(segments),
            "success": True,
            "error": None,
        }

        logger.info(
            "Transcription complete: %d segments, %d words, language=%s",
            len(segments), word_count, detected_language,
        )
        return result

    except FasterWhisperNotAvailableError:
        raise
    except TranscriptionError:
        raise
    except Exception as exc:
        logger.error("Transcription failed: %s", exc)
        raise TranscriptionError(f"Transcription failed: {exc}") from exc


def transcribe_audio_for_job(
    job_id: str,
    processing_dir: str,
    settings: dict,
) -> dict:
    """Transcribe audio for a pipeline job.

    Reads audio from PROCESSING/<job_id>/audio.wav
    and saves transcript to PROCESSING/<job_id>/transcript.json.

    Args:
        job_id: The job identifier.
        processing_dir: Path to the PROCESSING directory.
        settings: Pipeline settings dict.

    Returns a dict with transcription info and status.
    """
    transcription_cfg = settings.get("transcription", {})
    audio_cfg = settings.get("audio", {}).get("extraction", {})

    model_name = transcription_cfg.get("model", "base")
    language = transcription_cfg.get("language", None)
    device = transcription_cfg.get("device", "cpu")
    compute_type = transcription_cfg.get("compute_type", "int8")
    vad_filter = transcription_cfg.get("vad_filter", True)

    job_dir = os.path.join(processing_dir, job_id)
    audio_path = os.path.join(job_dir, "audio.wav")
    transcript_path = os.path.join(job_dir, "transcript.json")

    if not os.path.exists(audio_path):
        return {
            "success": False,
            "error": f"Audio file not found: {audio_path}",
            "output_path": None,
            "job_id": job_id,
        }

    try:
        result = transcribe_audio(
            audio_path=audio_path,
            model_name=model_name,
            language=language,
            device=device,
            compute_type=compute_type,
            vad_filter=vad_filter,
        )

        # Save transcript to JSON
        transcript_data = {
            "job_id": job_id,
            "source_audio": result.get("source_audio"),
            "model": result.get("model"),
            "device": result.get("device"),
            "language": result.get("language"),
            "language_probability": result.get("language_probability"),
            "duration": result.get("duration"),
            "segment_count": result.get("segment_count"),
            "word_count": result.get("word_count"),
            "transcription_timestamp": __import__("datetime").datetime.now().isoformat(),
            "segments": result.get("segments", []),
            "success": result.get("success", False),
            "error": result.get("error"),
        }

        # Ensure output directory exists
        os.makedirs(job_dir, exist_ok=True)

        with open(transcript_path, "w", encoding="utf-8") as f:
            json.dump(transcript_data, f, indent=2, ensure_ascii=False)

        result["job_id"] = job_id
        result["output_path"] = transcript_path
        result["transcript_path"] = transcript_path

        logger.info(
            "Transcript saved to %s (%d segments)",
            transcript_path, result.get("segment_count", 0),
        )
        return result

    except (FasterWhisperNotAvailableError, TranscriptionError) as exc:
        logger.error("Transcription failed for job %s: %s", job_id, exc)
        return {
            "success": False,
            "error": str(exc),
            "output_path": None,
            "job_id": job_id,
        }