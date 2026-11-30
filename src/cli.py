"""Command-line interface for AI Video Studio.

Commands:
  python main.py run      - Scan X_RAW and process new videos
  python main.py status   - Show all job statuses
  python main.py list     - List EDL recommendations for a job
  python main.py show     - Show details of one EDL recommendation
  python main.py accept   - Accept an EDL recommendation
  python main.py reject   - Reject an EDL recommendation
  python main.py modify   - Interactively modify an EDL recommendation
  python main.py review   - Display a read-only EDL review summary
  python main.py plan     - Compile a read-only edit plan for a job
  python main.py render   - Render an edit plan to a new video
"""

import argparse
import logging
import logging.handlers
import os
import sqlite3
import sys
from pathlib import Path

# Ensure src is importable when run from project root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import load_settings, run_pipeline, run_all_pending, get_pipeline_status, get_db_path, resolve_path
from db import init_db, get_job, get_job_readonly
from edl import load_edl, get_edl_path, update_edl_recommendation_status, update_edl_recommendation, build_edit_plan
from render import (
    render_edit_plan,
    RenderError,
    RENDERED_FILENAME,
    DEFAULT_VIDEO_CODEC,
    DEFAULT_AUDIO_CODEC,
    DEFAULT_CRF,
    DEFAULT_PRESET,
)
from metadata import FFmpegNotFoundError

logger = logging.getLogger("cli")


def setup_logging(logs_dir: str = "LOGS") -> None:
    """Configure logging to both stdout and a log file.

    Creates the LOGS directory automatically. Logs are written to
    LOGS/pipeline.log with timestamps and log levels.
    """
    # Resolve logs directory relative to project root
    resolved_logs_dir = resolve_path(logs_dir)
    os.makedirs(resolved_logs_dir, exist_ok=True)

    log_file = os.path.join(resolved_logs_dir, "pipeline.log")

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Clear any existing handlers to avoid duplicates on re-config
    root_logger.handlers.clear()

    # Console handler (stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    logger.info("Logging initialized. Log file: %s", log_file)


def cmd_run(args) -> None:
    """Run the pipeline for new videos in X_RAW."""
    settings = load_settings(args.config_dir)
    db_path = settings["paths"]["db_path"]

    # Set up logging (console + file)
    logs_dir = settings["paths"].get("logs_dir", "LOGS")
    setup_logging(logs_dir)

    # Initialize database
    init_db(db_path)

    # Check FFmpeg availability early with a clear error
    from metadata import check_ffmpeg_available, FFmpegNotFoundError
    try:
        check_ffmpeg_available(
            ffmpeg_exe=settings["ffmpeg"]["ffmpeg_exe"],
            ffprobe_exe=settings["ffmpeg"]["ffprobe_exe"],
        )
    except FFmpegNotFoundError as exc:
        logger.error(str(exc))
        sys.exit(1)

    # Process all pending videos
    results = run_all_pending(settings, db_path)

    print("\n=== Pipeline Run Complete ===")
    for r in results:
        if r.get("skipped"):
            print(f"  [SKIP] {r['job_id']} (already completed)")
        elif r.get("is_duplicate"):
            print(f"  [DUPLICATE] {r['job_id']} -> {r.get('existing_job_id')}")
        elif r.get("error"):
            print(f"  [ERROR] {r.get('job_id', 'unknown')}: {r['error']}")
        else:
            print(f"  [OK] {r['job_id']} -> stage: {r['current_stage']}")
    print()


def cmd_status(args) -> None:
    """Display all job statuses."""
    settings = load_settings(args.config_dir)
    db_path = settings["paths"]["db_path"]
    init_db(db_path)

    # Set up logging for status command too
    logs_dir = settings["paths"].get("logs_dir", "LOGS")
    setup_logging(logs_dir)

    jobs = get_pipeline_status(db_path)

    if not jobs:
        print("No jobs found.")
        return

    print("\n=== Job Status ===")
    print(f"{'Job ID':<30} {'Status':<20} {'Stage':<15} {'Source'}")
    print("-" * 90)
    for j in jobs:
        source = j["source_path"]
        if len(source) > 40:
            source = "..." + source[-37:]
        print(f"{j['job_id']:<30} {j['status']:<20} {j['current_stage']:<15} {source}")
    print()


def cmd_list(args) -> None:
    """List EDL recommendations for a job (read-only)."""
    settings = load_settings(args.config_dir)
    db_path = settings["paths"]["db_path"]
    init_db(db_path)

    job = get_job(db_path, args.job_id)
    if job is None:
        print(f"Job not found: {args.job_id}")
        sys.exit(1)

    processing_dir = settings["paths"]["processing_dir"]
    job_dir = os.path.join(resolve_path(processing_dir), args.job_id)
    edl_path = get_edl_path(job_dir)

    if not os.path.exists(edl_path):
        print(f"EDL file not found: {edl_path}")
        sys.exit(1)

    try:
        edl_doc = load_edl(job_dir)
    except Exception as exc:
        print(f"Failed to load EDL: {exc}")
        sys.exit(1)

    recs = edl_doc.recommendations
    print(f"\n=== EDL Recommendations: {args.job_id} ({len(recs)}) ===")
    if not recs:
        print("No recommendations.")
        print()
        return

    for r in recs:
        print(f"- {r.id}")
        print(f"    status: {r.review_status}")
        print(f"    classification: {r.classification}")
        print(f"    time: {r.start:.2f} - {r.end:.2f} (dur {r.duration:.2f})")
        print(f"    reason: {r.reason}")
    print()


def cmd_show(args) -> None:
    """Show details of one EDL recommendation (read-only)."""
    settings = load_settings(args.config_dir)
    db_path = settings["paths"]["db_path"]
    init_db(db_path)

    job = get_job(db_path, args.job_id)
    if job is None:
        print(f"Job not found: {args.job_id}")
        sys.exit(1)

    processing_dir = settings["paths"]["processing_dir"]
    job_dir = os.path.join(resolve_path(processing_dir), args.job_id)
    edl_path = get_edl_path(job_dir)

    if not os.path.exists(edl_path):
        print(f"EDL file not found: {edl_path}")
        sys.exit(1)

    try:
        edl_doc = load_edl(job_dir)
    except Exception as exc:
        print(f"Failed to load EDL: {exc}")
        sys.exit(1)

    target = None
    for r in edl_doc.recommendations:
        if r.id == args.rec_id:
            target = r
            break

    if target is None:
        print(f"Recommendation not found: {args.rec_id}")
        sys.exit(1)

    r = target
    print(f"\n=== Recommendation: {r.id} ===")
    print(f"review_status: {r.review_status}")
    print(f"type: {r.type}")
    print(f"classification: {r.classification}")
    print(f"start: {r.start}")
    print(f"end: {r.end}")
    print(f"duration: {r.duration}")
    print(f"confidence: {r.confidence}")
    print(f"reason: {r.reason}")
    print(f"risk: {r.risk}")
    print(f"uncertainty: {r.uncertainty}")
    print(f"context_before: {r.transcript_context_before}")
    print(f"context_after: {r.transcript_context_after}")
    print()


def cmd_accept(args) -> None:
    """Accept an EDL recommendation (mutates EDL via existing updater)."""
    settings = load_settings(args.config_dir)
    db_path = settings["paths"]["db_path"]
    init_db(db_path)

    job = get_job(db_path, args.job_id)
    if job is None:
        print(f"Job not found: {args.job_id}")
        sys.exit(1)

    processing_dir = settings["paths"]["processing_dir"]
    job_dir = os.path.join(resolve_path(processing_dir), args.job_id)
    edl_path = get_edl_path(job_dir)

    if not os.path.exists(edl_path):
        print(f"EDL file not found: {edl_path}")
        sys.exit(1)

    try:
        update_edl_recommendation_status(job_dir, args.rec_id, "accepted")
    except Exception as exc:
        print(f"Failed to accept recommendation: {exc}")
        sys.exit(1)

    print(f"Accepted recommendation {args.rec_id} for job {args.job_id}.")


def cmd_reject(args) -> None:
    """Reject an EDL recommendation (mutates EDL via existing updater)."""
    settings = load_settings(args.config_dir)
    db_path = settings["paths"]["db_path"]
    init_db(db_path)

    job = get_job(db_path, args.job_id)
    if job is None:
        print(f"Job not found: {args.job_id}")
        sys.exit(1)

    processing_dir = settings["paths"]["processing_dir"]
    job_dir = os.path.join(resolve_path(processing_dir), args.job_id)
    edl_path = get_edl_path(job_dir)

    if not os.path.exists(edl_path):
        print(f"EDL file not found: {edl_path}")
        sys.exit(1)

    try:
        update_edl_recommendation_status(job_dir, args.rec_id, "rejected")
    except Exception as exc:
        print(f"Failed to reject recommendation: {exc}")
        sys.exit(1)

    print(f"Rejected recommendation {args.rec_id} for job {args.job_id}.")


def cmd_review(args) -> None:
    """Display a read-only review summary of an EDL document.

    This command is strictly read-only: it never initializes the database
    (no schema creation), never writes to the database, and never creates a
    missing database file. The job lookup uses a genuinely read-only SQLite
    connection.
    """
    settings = load_settings(args.config_dir)
    db_path = settings["paths"]["db_path"]

    try:
        job = get_job_readonly(db_path, args.job_id)
    except FileNotFoundError:
        print(f"Database not found: {db_path}")
        sys.exit(1)
    except sqlite3.DatabaseError as exc:
        print(f"Database error: {exc}")
        sys.exit(1)

    if job is None:
        print(f"Job not found: {args.job_id}")
        sys.exit(1)

    processing_dir = settings["paths"]["processing_dir"]
    job_dir = os.path.join(resolve_path(processing_dir), args.job_id)
    edl_path = get_edl_path(job_dir)

    if not os.path.exists(edl_path):
        print(f"EDL file not found: {edl_path}")
        sys.exit(1)

    try:
        edl_doc = load_edl(job_dir)
    except Exception as exc:
        print(f"Failed to load EDL: {exc}")
        sys.exit(1)

    recs = edl_doc.recommendations
    summary = edl_doc.summary

    pending = summary.by_review_status.get("pending", 0)
    accepted = summary.by_review_status.get("accepted", 0)
    rejected = summary.by_review_status.get("rejected", 0)
    modified = summary.by_review_status.get("modified", 0)

    risks = sorted({r.risk for r in recs})
    uncertainties = sorted({r.uncertainty for r in recs})

    print(f"\n=== EDL Review: {args.job_id} ===")
    print(f"job_id: {args.job_id}")
    print(f"source_video: {edl_doc.source_video}")
    print(f"source_duration: {edl_doc.source_duration}")
    print(f"total_recommendations: {summary.total_recommendations}")
    print(f"pending: {pending}")
    print(f"accepted: {accepted}")
    print(f"rejected: {rejected}")
    print(f"modified: {modified}")
    print("classification_distribution:")
    for name in sorted(summary.by_classification):
        print(f"  {name}: {summary.by_classification[name]}")
    print(f"total_proposed_duration: {summary.total_proposed_duration}")
    print(f"total_potentially_removable_duration: {summary.total_potentially_removable_duration}")
    print(f"risks: {', '.join(risks) if risks else 'none'}")
    print(f"uncertainties: {', '.join(uncertainties) if uncertainties else 'none'}")
    if pending:
        print(f"overview: {pending} recommendation(s) pending review.")
    else:
        print("overview: all recommendations reviewed.")
    print()


def cmd_plan(args) -> None:
    """Compile and display a read-only edit plan for a job.

    Strictly read-only: uses the read-only DB lookup, never initializes the
    database, never writes to the database or EDL, and never touches media.
    """
    settings = load_settings(args.config_dir)
    db_path = settings["paths"]["db_path"]

    try:
        job = get_job_readonly(db_path, args.job_id)
    except FileNotFoundError:
        print(f"Database not found: {db_path}")
        sys.exit(1)
    except sqlite3.DatabaseError as exc:
        print(f"Database error: {exc}")
        sys.exit(1)

    if job is None:
        print(f"Job not found: {args.job_id}")
        sys.exit(1)

    processing_dir = settings["paths"]["processing_dir"]
    job_dir = os.path.join(resolve_path(processing_dir), args.job_id)
    edl_path = get_edl_path(job_dir)

    if not os.path.exists(edl_path):
        print(f"EDL file not found: {edl_path}")
        sys.exit(1)

    try:
        edl_doc = load_edl(job_dir)
    except Exception as exc:
        print(f"Failed to load EDL: {exc}")
        sys.exit(1)

    plan = build_edit_plan(edl_doc)

    print("\nEDIT PLAN")
    print(f"Job ID: {plan.job_id}")
    print(f"Source: {plan.source_video}")
    print(f"Source Duration: {plan.source_duration:.2f} seconds")
    print(f"Review Complete: {'Yes' if plan.review_complete else 'No'}")

    print("\nREMOVALS")
    if plan.removals:
        for i, seg in enumerate(plan.removals, 1):
            print(f"{i}. {seg.start:.2f} - {seg.end:.2f} | {seg.duration:.2f} seconds")
    else:
        print("None")

    print("\nKEEPS")
    if plan.keeps:
        for i, seg in enumerate(plan.keeps, 1):
            print(f"{i}. {seg.start:.2f} - {seg.end:.2f} | {seg.duration:.2f} seconds")
    else:
        print("None")

    print("\nSUMMARY")
    print(f"Removal Segments: {plan.removal_count}")
    print(f"Total Removed: {plan.removed_duration:.2f} seconds")
    print(f"Total Kept: {plan.kept_duration:.2f} seconds")
    print()


def cmd_render(args) -> None:
    """Render a compiled edit plan to a new video file (read-only).

    Strictly read-only: never initializes the database, never writes to the
    database or EDL, never executes the analysis pipeline, and never modifies
    the source media. The rendered output is created under Y_FINAL/<job_id>/.
    """
    settings = load_settings(args.config_dir)
    db_path = settings["paths"]["db_path"]
    ffmpeg_cfg = settings["ffmpeg"]
    rendering_cfg = settings.get("rendering", {})

    # Read-only job lookup: no init_db, no schema creation, no writes.
    try:
        job = get_job_readonly(db_path, args.job_id)
    except FileNotFoundError:
        print(f"Database not found: {db_path}")
        sys.exit(1)
    except sqlite3.DatabaseError as exc:
        print(f"Database error: {exc}")
        sys.exit(1)

    if job is None:
        print(f"Job not found: {args.job_id}")
        sys.exit(1)

    processing_dir = settings["paths"]["processing_dir"]
    output_dir_base = settings["paths"]["output_dir"]
    job_dir = os.path.join(resolve_path(processing_dir), args.job_id)
    edl_path = get_edl_path(job_dir)

    if not os.path.exists(edl_path):
        print(f"EDL file not found: {edl_path}")
        sys.exit(1)

    try:
        edl_doc = load_edl(job_dir)
    except Exception as exc:
        print(f"Failed to load EDL: {exc}")
        sys.exit(1)

    plan = build_edit_plan(edl_doc)

    if not plan.keeps:
        print(
            "Error: Edit plan has no keep segments; refusing to render an "
            "empty video."
        )
        sys.exit(1)

    # Resolve the source video. Read-only: the source is never modified.
    source_path = job.get("source_path") or edl_doc.source_video
    if not source_path:
        print("Error: Job has no source video path.")
        sys.exit(1)
    if not os.path.isabs(source_path):
        source_path = resolve_path(source_path)

    if not os.path.exists(source_path):
        print(f"Error: Source video not found: {source_path}")
        sys.exit(1)
    if not os.path.isfile(source_path):
        print(f"Error: Source path is not a regular file: {source_path}")
        sys.exit(1)

    # Output location: Y_FINAL/<job_id>/edited_video.mp4
    final_output_dir = os.path.join(resolve_path(output_dir_base), args.job_id)
    os.makedirs(final_output_dir, exist_ok=True)
    final_output = os.path.join(final_output_dir, RENDERED_FILENAME)

    # Never overwrite an existing rendered output.
    if os.path.exists(final_output):
        print(
            f"Error: Rendered output already exists and will not be "
            f"overwritten: {final_output}"
        )
        print("Remove or rename the existing file before re-rendering.")
        sys.exit(1)

    try:
        result = render_edit_plan(
            source_path=source_path,
            edit_plan=plan,
            output_path=final_output,
            ffmpeg_exe=ffmpeg_cfg["ffmpeg_exe"],
            ffprobe_exe=ffmpeg_cfg["ffprobe_exe"],
            video_codec=rendering_cfg.get("video_codec", DEFAULT_VIDEO_CODEC),
            audio_codec=rendering_cfg.get("audio_codec", DEFAULT_AUDIO_CODEC),
            crf=rendering_cfg.get("crf", DEFAULT_CRF),
            preset=rendering_cfg.get("preset", DEFAULT_PRESET),
        )
    except FFmpegNotFoundError as exc:
        print(str(exc))
        sys.exit(1)
    except RenderError as exc:
        print(f"Render failed: {exc}")
        sys.exit(1)

    print("\n=== Render Complete ===")
    print(f"Job ID: {result.job_id}")
    print(f"Source: {source_path}")
    print(f"Output: {result.output_path}")
    print(f"Size: {result.output_size_bytes} bytes")
    print(f"Duration: {result.duration_seconds:.3f} seconds")
    print(f"Video stream: {result.has_video} ({result.video_codec})")
    print(f"Audio stream: {result.has_audio} ({result.audio_codec})")
    print(f"Keep segments: {len(result.keep_segments)}")
    print(f"Planned kept duration: {result.kept_duration:.3f} seconds")
    print()


def cmd_modify(args) -> None:
    """Interactively modify an EDL recommendation."""
    settings = load_settings(args.config_dir)
    db_path = settings["paths"]["db_path"]
    init_db(db_path)

    job = get_job(db_path, args.job_id)
    if job is None:
        print(f"Job not found: {args.job_id}")
        sys.exit(1)

    processing_dir = settings["paths"]["processing_dir"]
    job_dir = os.path.join(resolve_path(processing_dir), args.job_id)
    edl_path = get_edl_path(job_dir)

    if not os.path.exists(edl_path):
        print(f"EDL file not found: {edl_path}")
        sys.exit(1)

    try:
        edl_doc = load_edl(job_dir)
    except Exception as exc:
        print(f"Failed to load EDL: {exc}")
        sys.exit(1)

    target = None
    for r in edl_doc.recommendations:
        if r.id == args.rec_id:
            target = r
            break
    if target is None:
        print(f"Recommendation not found: {args.rec_id}")
        sys.exit(1)

    print("\nCurrent values (press Enter to keep):")
    fields = [
        ("classification", target.classification),
        ("start", target.start),
        ("end", target.end),
        ("confidence", target.confidence),
        ("reason", target.reason),
        ("transcript_context_before", target.transcript_context_before),
        ("transcript_context_after", target.transcript_context_after),
        ("risk", target.risk),
        ("uncertainty", target.uncertainty),
    ]

    updates = {}
    try:
        for name, current in fields:
            raw = input(f"{name} [{current}]: ").strip()
            if raw == "":
                continue
            if name in ("start", "end", "confidence"):
                try:
                    updates[name] = float(raw)
                except ValueError:
                    print(f"Invalid numeric value for {name}: {raw}")
                    return
            else:
                updates[name] = raw
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        return

    if not updates:
        print("No changes.")
        return

    print("\nProposed changes:")
    for k, v in updates.items():
        print(f"  {k}: {v}")

    try:
        confirm = input("Save changes? (y/yes): ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        return
    if confirm not in ("y", "yes"):
        print("Cancelled.")
        return

    try:
        update_edl_recommendation(job_dir, args.rec_id, updates)
    except Exception as exc:
        print(f"Failed to modify recommendation: {exc}")
        sys.exit(1)

    print(f"Modified recommendation {args.rec_id} for job {args.job_id}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI Video Studio - Local-first automated video editing pipeline"
    )
    parser.add_argument(
        "--config-dir",
        default="CONFIG",
        help="Path to configuration directory (default: CONFIG)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    run_parser = subparsers.add_parser("run", help="Process new videos from X_RAW")
    run_parser.set_defaults(func=cmd_run)

    status_parser = subparsers.add_parser("status", help="Show all job statuses")
    status_parser.set_defaults(func=cmd_status)

    list_parser = subparsers.add_parser("list", help="List EDL recommendations for a job")
    list_parser.add_argument("job_id", help="Job ID")
    list_parser.set_defaults(func=cmd_list)

    show_parser = subparsers.add_parser("show", help="Show details of one EDL recommendation")
    show_parser.add_argument("job_id", help="Job ID")
    show_parser.add_argument("rec_id", help="Recommendation ID")
    show_parser.set_defaults(func=cmd_show)

    accept_parser = subparsers.add_parser("accept", help="Accept an EDL recommendation")
    accept_parser.add_argument("job_id", help="Job ID")
    accept_parser.add_argument("rec_id", help="Recommendation ID")
    accept_parser.set_defaults(func=cmd_accept)

    reject_parser = subparsers.add_parser("reject", help="Reject an EDL recommendation")
    reject_parser.add_argument("job_id", help="Job ID")
    reject_parser.add_argument("rec_id", help="Recommendation ID")
    reject_parser.set_defaults(func=cmd_reject)

    modify_parser = subparsers.add_parser("modify", help="Interactively modify an EDL recommendation")
    modify_parser.add_argument("job_id", help="Job ID")
    modify_parser.add_argument("rec_id", help="Recommendation ID")
    modify_parser.set_defaults(func=cmd_modify)

    review_parser = subparsers.add_parser("review", help="Display a read-only EDL review summary")
    review_parser.add_argument("job_id", help="Job ID")
    review_parser.set_defaults(func=cmd_review)

    plan_parser = subparsers.add_parser("plan", help="Compile a read-only edit plan for a job")
    plan_parser.add_argument("job_id", help="Job ID")
    plan_parser.set_defaults(func=cmd_plan)

    render_parser = subparsers.add_parser("render", help="Render an edit plan to a new video")
    render_parser.add_argument("job_id", help="Job ID")
    render_parser.set_defaults(func=cmd_render)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()