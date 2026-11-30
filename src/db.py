"""SQLite job tracking database for AI Video Studio.

Stores processing state for each video job so the pipeline can
resume, track progress, and avoid duplicate work.
"""

import sqlite3
import os
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# Sentinel value meaning "do not modify this field"
_DONT_TOUCH = object()


def get_db_path(config_dir: str = "CONFIG") -> str:
    """Return the path to the SQLite database file."""
    return os.path.join(config_dir, "jobs.db")


def init_db(db_path: str) -> None:
    """Initialize the database and create the jobs table if it doesn't exist.

    Safe to call multiple times. Does not modify existing data.
    """
    # Ensure the directory exists
    db_dir = os.path.dirname(db_path)
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT UNIQUE NOT NULL,
                source_path TEXT NOT NULL,
                source_hash TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                current_stage TEXT NOT NULL DEFAULT 'ingest',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                error_message TEXT,
                output_path TEXT,
                metadata_path TEXT,
                transcript_path TEXT,
                edl_path TEXT,
                qc_report_path TEXT
            )
        """)
        conn.commit()
        logger.info("Database initialized at %s", db_path)
    finally:
        conn.close()


def get_connection(db_path: str) -> sqlite3.Connection:
    """Open a connection to the database."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def create_job(
    db_path: str,
    job_id: str,
    source_path: str,
    source_hash: str | None = None,
) -> int:
    """Insert a new job record. Returns the job row ID.

    Raises ValueError if a job with the same job_id already exists.
    """
    now = datetime.now().isoformat()
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO jobs
                (job_id, source_path, source_hash, status, current_stage,
                 created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (job_id, source_path, source_hash, "pending", "ingest",
             now, now),
        )
        conn.commit()
        row_id = cursor.lastrowid
        logger.info("Created job %s (row %d) for %s", job_id, row_id, source_path)
        return row_id
    except sqlite3.IntegrityError as exc:
        logger.warning("Job %s already exists: %s", job_id, exc)
        raise ValueError(f"Job {job_id} already exists") from exc
    finally:
        conn.close()


def job_exists(db_path: str, job_id: str) -> bool:
    """Return True if a job with the given job_id already exists."""
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM jobs WHERE job_id = ?", (job_id,))
        return cursor.fetchone() is not None
    finally:
        conn.close()


def get_job(db_path: str, job_id: str) -> dict | None:
    """Return a job record as a dictionary, or None if not found."""
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return dict(row)
    finally:
        conn.close()


def _build_readonly_uri(db_path: str) -> str:
    """Build a SQLite read-only URI for *db_path* (Windows-safe).

    Uses :meth:`pathlib.Path.resolve` to obtain an absolute path and
    :meth:`pathlib.Path.as_uri` to produce a correctly percent-encoded
    ``file:///`` URI (e.g. ``file:///C:/Users/.../jobs.db``). The
    ``mode=ro`` query parameter forces SQLite to open the database in a
    genuinely read-only mode, so a missing file is never created and no
    writes are permitted.
    """
    absolute = Path(db_path).resolve()
    return absolute.as_uri() + "?mode=ro"


def get_job_readonly(db_path: str, job_id: str) -> dict | None:
    """Return a job record using a genuinely read-only connection.

    Opens an existing SQLite database in read-only mode (URI ``mode=ro``)
    so that no schema is created, no rows are modified, and a missing
    database file is never created. Only a single ``SELECT`` is executed.
    Returns the same ``dict`` representation as :func:`get_job`, or
    ``None`` when the job does not exist.

    Raises:
        FileNotFoundError: If the database file does not exist. This is
            reported explicitly rather than being conflated with a missing
            job.
        sqlite3.DatabaseError: If the database is invalid/corrupt or cannot
            be opened read-only. Other SQLite failures propagate as
            ``sqlite3.Error`` subclasses.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")

    uri = _build_readonly_uri(db_path)
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return dict(row)
    finally:
        conn.close()


def update_job_status(
    db_path: str,
    job_id: str,
    status: str,
    current_stage: str | None = None,
    error_message: str | None = None,
    clear_error: bool = False,
) -> None:
    """Update a job's status and optionally its current stage and error message.

    Args:
        db_path: Path to the SQLite database.
        job_id: The job identifier.
        status: New status string (e.g. 'pending', 'running', 'completed', 'failed').
        current_stage: New current stage string, or None to leave unchanged.
        error_message: New error message string, or None to leave unchanged.
        clear_error: If True, clears the error message (sets to None).
                     If False (default), an existing error message is preserved
                     unless error_message is explicitly provided.
    """
    now = datetime.now().isoformat()
    conn = get_connection(db_path)
    try:
        # Determine the new error_message value
        if clear_error:
            new_error = None  # explicitly clear to None
        elif error_message is not None:
            new_error = error_message
        else:
            new_error = _DONT_TOUCH  # sentinel: leave existing value unchanged

        if current_stage is not None:
            if new_error is not _DONT_TOUCH:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    UPDATE jobs
                    SET status = ?, current_stage = ?, updated_at = ?,
                        error_message = ?
                    WHERE job_id = ?
                    """,
                    (status, current_stage, now, new_error, job_id),
                )
            else:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    UPDATE jobs
                    SET status = ?, current_stage = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (status, current_stage, now, job_id),
                )
        else:
            if new_error is not _DONT_TOUCH:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    UPDATE jobs
                    SET status = ?, updated_at = ?, error_message = ?
                    WHERE job_id = ?
                    """,
                    (status, now, new_error, job_id),
                )
            else:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    UPDATE jobs
                    SET status = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (status, now, job_id),
                )
        conn.commit()
        if cursor.rowcount == 0:
            logger.warning("update_job_status: no job found for %s", job_id)
        else:
            logger.info("Job %s status -> %s (stage: %s)",
                        job_id, status, current_stage)
    finally:
        conn.close()


def update_job_paths(
    db_path: str,
    job_id: str,
    metadata_path: str | None = None,
    transcript_path: str | None = None,
    edl_path: str | None = None,
    qc_report_path: str | None = None,
    output_path: str | None = None,
) -> None:
    """Update output file paths for a job."""
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE jobs
            SET metadata_path = COALESCE(?, metadata_path),
                transcript_path = COALESCE(?, transcript_path),
                edl_path = COALESCE(?, edl_path),
                qc_report_path = COALESCE(?, qc_report_path),
                output_path = COALESCE(?, output_path),
                updated_at = ?
            WHERE job_id = ?
            """,
            (metadata_path, transcript_path, edl_path, qc_report_path,
             output_path, datetime.now().isoformat(), job_id),
        )
        conn.commit()
        if cursor.rowcount == 0:
            logger.warning("update_job_paths: no job found for %s", job_id)
    finally:
        conn.close()


def list_jobs(db_path: str) -> list[dict]:
    """Return all jobs ordered by creation time (newest first)."""
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC"
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()