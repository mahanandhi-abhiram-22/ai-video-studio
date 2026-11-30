"""Ingestion module for AI Video Studio.

Scans X_RAW for new video files, detects duplicates by file hash,
and copies files to PROCESSING/<job_id>/ as working copies.

Original files in X_RAW are never modified or deleted.
"""

import hashlib
import logging
import os
import shutil
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

# Supported video extensions
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".wmv", ".flv", ".webm"}


def compute_file_hash(file_path: str, chunk_size: int = 8192) -> str:
    """Compute SHA-256 hash of a file for duplicate detection.

    Reads the file in chunks to handle large video files without
    loading the entire file into memory.
    """
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            sha256.update(chunk)
    return sha256.hexdigest()


def is_video_file(file_path: str) -> bool:
    """Return True if the file has a supported video extension."""
    return Path(file_path).suffix.lower() in VIDEO_EXTENSIONS


def scan_input_dir(input_dir: str) -> list[str]:
    """Scan the input directory for video files.

    Returns a sorted list of absolute file paths for video files found.
    Returns an empty list if the directory doesn't exist or has no videos.
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        logger.warning("Input directory does not exist: %s", input_dir)
        return []

    video_files = []
    for entry in sorted(input_path.iterdir()):
        if entry.is_file() and is_video_file(str(entry)):
            video_files.append(str(entry.resolve()))

    logger.info("Found %d video file(s) in %s", len(video_files), input_dir)
    return video_files


def is_duplicate_by_hash(db_path: str, source_hash: str) -> str | None:
    """Check if a job with the same source_hash already exists in the DB.

    Returns the existing job_id if a duplicate is found, else None.
    """
    from db import get_connection

    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT job_id FROM jobs WHERE source_hash = ?", (source_hash,)
        )
        row = cursor.fetchone()
        if row:
            return row["job_id"]
        return None
    finally:
        conn.close()


def _copy_file_atomic(source_path: str, dest_path: str) -> None:
    """Copy source_path to dest_path atomically using a temp file.

    The file is copied to a temporary file in the same directory as
    dest_path, then renamed to dest_path. This prevents interrupted
    copies from leaving a partial file that looks valid.

    The original source file is never modified.
    """
    dest_dir = os.path.dirname(dest_path)
    os.makedirs(dest_dir, exist_ok=True)

    # Create a temp file in the same directory (ensures same filesystem
    # for atomic rename on Windows)
    fd, temp_path = tempfile.mkstemp(
        dir=dest_dir, prefix=".tmp_copy_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as temp_f:
            with open(source_path, "rb") as src_f:
                while True:
                    chunk = src_f.read(8192)
                    if not chunk:
                        break
                    temp_f.write(chunk)
            # Flush to disk before rename
            temp_f.flush()
            os.fsync(temp_f.fileno())

        # Atomic rename: temp file -> final destination
        os.replace(temp_path, dest_path)
    except BaseException:
        # Clean up temp file if anything goes wrong
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        raise


def copy_to_processing(
    source_path: str,
    processing_dir: str,
    job_id: str,
    verify_hash: bool = True,
) -> str:
    """Copy the source video to PROCESSING/<job_id>/input.mp4.

    Returns the path to the working copy.
    The original file in X_RAW is never modified.

    If a working copy already exists, its integrity is verified by
    comparing SHA-256 hashes against the source. If the hashes match,
    the existing copy is reused. If they don't match (e.g. a partial
    or corrupted copy from an interrupted run), the copy is replaced.
    """
    job_dir = os.path.join(processing_dir, job_id)
    os.makedirs(job_dir, exist_ok=True)

    dest_path = os.path.join(job_dir, "input.mp4")

    # If a working copy already exists, verify its integrity
    if os.path.exists(dest_path):
        if verify_hash:
            try:
                dest_hash = compute_file_hash(dest_path)
                source_hash = compute_file_hash(source_path)
                if dest_hash == source_hash:
                    logger.info("Working copy already exists and matches: %s",
                                dest_path)
                    return dest_path
                else:
                    logger.warning(
                        "Working copy hash mismatch for %s; re-copying",
                        dest_path,
                    )
            except OSError as exc:
                logger.warning(
                    "Could not verify working copy %s: %s; re-copying",
                    dest_path,
                    exc,
                )

    # Copy atomically: temp file then rename
    _copy_file_atomic(source_path, dest_path)
    logger.info("Copied %s -> %s", source_path, dest_path)
    return dest_path


def ingest_video(
    source_path: str,
    processing_dir: str,
    db_path: str,
) -> dict:
    """Ingest a single video file.

    Steps:
    1. Compute file hash for duplicate detection
    2. Check for duplicates in the database
    3. Copy to PROCESSING/<job_id>/ as working copy
    4. Return ingestion result dict

    Returns a dict with keys:
      - job_id: str
      - source_path: str
      - source_hash: str
      - working_copy: str
      - is_duplicate: bool
      - existing_job_id: str | None
      - error: str | None
    """
    result = {
        "job_id": None,
        "source_path": source_path,
        "source_hash": None,
        "working_copy": None,
        "is_duplicate": False,
        "existing_job_id": None,
        "error": None,
    }

    if not os.path.exists(source_path):
        result["error"] = f"Source file not found: {source_path}"
        logger.error(result["error"])
        return result

    # Compute hash
    try:
        source_hash = compute_file_hash(source_path)
        result["source_hash"] = source_hash
        logger.info("Computed hash for %s: %s", source_path, source_hash)
    except OSError as exc:
        result["error"] = f"Failed to read source file: {exc}"
        logger.error(result["error"])
        return result

    # Generate job_id from filename (without extension) + hash prefix
    source_name = Path(source_path).stem
    job_id = f"{source_name}_{source_hash[:12]}"
    result["job_id"] = job_id

    # Check for duplicate by hash
    existing_job = is_duplicate_by_hash(db_path, source_hash)
    if existing_job:
        result["is_duplicate"] = True
        result["existing_job_id"] = existing_job
        logger.info("Duplicate detected: %s already processed as %s",
                    source_path, existing_job)
        return result

    # Copy to processing directory (with integrity verification)
    try:
        working_copy = copy_to_processing(source_path, processing_dir, job_id)
        result["working_copy"] = working_copy
    except OSError as exc:
        result["error"] = f"Failed to copy to processing: {exc}"
        logger.error(result["error"])
        return result

    return result