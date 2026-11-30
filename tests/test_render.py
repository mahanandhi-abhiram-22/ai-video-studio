"""Tests for Phase 4.0 - First safe video rendering engine (src/render.py).

All rendering tests use synthetic media generated in temporary directories.
No original/user media is ever used as a test fixture, and no media is
modified during testing.
"""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from render import (
    render_edit_plan,
    RenderError,
    RenderResult,
    RENDERED_FILENAME,
    DEFAULT_VIDEO_CODEC,
    DEFAULT_AUDIO_CODEC,
    DEFAULT_CRF,
    DEFAULT_PRESET,
)
from edl import EditPlan, EditSegment
from metadata import FFmpegNotFoundError


def _ffmpeg_available() -> bool:
    """Return True if FFmpeg and FFprobe are usable on this system."""
    for exe in ("ffmpeg", "ffprobe"):
        try:
            subprocess.run(
                [exe, "-version"], capture_output=True, check=False
            )
        except (FileNotFoundError, OSError):
            return False
    return True


HAS_FFMPEG = _ffmpeg_available()


def _make_plan(
    job_id: str = "job1",
    source_video: str = "source.mp4",
    source_duration: float = 10.0,
    keeps=None,
    removals=None,
) -> EditPlan:
    """Build an EditPlan for testing."""
    if keeps is None:
        keeps = [EditSegment(start=0.0, end=10.0, duration=10.0)]
    if removals is None:
        removals = []
    kept_duration = round(sum(seg.duration for seg in keeps), 6)
    removed_duration = round(sum(seg.duration for seg in removals), 6)
    return EditPlan(
        job_id=job_id,
        source_video=source_video,
        source_duration=source_duration,
        removals=list(removals),
        keeps=list(keeps),
        removed_duration=removed_duration,
        kept_duration=kept_duration,
        removal_count=len(removals),
        review_complete=True,
    )


def _make_video(
    path: str, duration: float = 10.0, with_audio: bool = True
) -> None:
    """Generate a synthetic video file with real FFmpeg (test fixture only)."""
    cmd = [
        "ffmpeg", "-y", "-nostdin",
        "-f", "lavfi", "-i",
        f"testsrc=duration={duration}:size=320x240:rate=30",
    ]
    if with_audio:
        cmd.extend([
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
            "-c:v", "libx264", "-c:a", "aac", "-shortest",
        ])
    else:
        cmd.extend(["-c:v", "libx264", "-an"])
    cmd.append(path)
    subprocess.run(cmd, capture_output=True, check=True)


class _FakeFFmpegRunner:
    """Fake subprocess.run for FFmpeg/FFprobe error-path tests."""

    def __init__(
        self,
        *,
        render_fail: bool = False,
        probe_fail: bool = False,
        probe_no_video: bool = False,
        write_output: bool = True,
    ) -> None:
        self.render_fail = render_fail
        self.probe_fail = probe_fail
        self.probe_no_video = probe_no_video
        self.write_output = write_output
        self.calls = []
        self._ffprobe_call_count = 0

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        cmd = list(cmd)
        exe = os.path.basename(cmd[0])
        if "-version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if exe == "ffprobe":
            self._ffprobe_call_count += 1
            # First ffprobe call probes the source (must succeed for audio check);
            # subsequent calls probe the rendered output.
            if self.probe_fail and self._ffprobe_call_count > 1:
                return subprocess.CompletedProcess(cmd, 1, "", "ffprobe failed")
            streams = []
            if not self.probe_no_video:
                streams.append(
                    {"codec_type": "video", "codec_name": "h264", "width": 320, "height": 240}
                )
            streams.append({"codec_type": "audio", "codec_name": "aac"})
            data = {"format": {"duration": "5.0"}, "streams": streams}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(data), "")
        if exe == "ffmpeg":
            if self.render_fail:
                return subprocess.CompletedProcess(cmd, 1, "", "ffmpeg failed")
            if self.write_output:
                out_path = cmd[-1]
                try:
                    with open(out_path, "wb") as f:
                        f.write(b"\x00\x00\x00\x00fake-render-output")
                except OSError:
                    pass
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")


class TestRenderEditPlanIntegration(unittest.TestCase):
    """Integration tests that render real synthetic media with FFmpeg."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_render_single_keep_segment(self):
        src = self.temp_dir / "source.mp4"
        _make_video(str(src), duration=10.0, with_audio=True)
        out_dir = self.temp_dir / "Y_FINAL" / "job1"
        out = out_dir / RENDERED_FILENAME

        plan = _make_plan(
            job_id="job1",
            source_video=str(src),
            source_duration=10.0,
            keeps=[EditSegment(2.0, 7.0, 5.0)],
        )
        result = render_edit_plan(str(src), plan, str(out))

        self.assertTrue(out.exists())
        self.assertEqual(result.output_path, str(out))
        self.assertGreater(result.output_size_bytes, 0)
        self.assertTrue(result.has_video)
        self.assertTrue(result.has_audio)
        self.assertAlmostEqual(result.duration_seconds, 5.0, delta=1.0)
        self.assertEqual(result.keep_segments, [(2.0, 7.0)])
        self.assertTrue(src.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_render_multiple_keep_segments(self):
        src = self.temp_dir / "source.mp4"
        _make_video(str(src), duration=12.0, with_audio=True)
        out_dir = self.temp_dir / "Y_FINAL" / "job2"
        out = out_dir / RENDERED_FILENAME

        plan = _make_plan(
            job_id="job2",
            source_video=str(src),
            source_duration=12.0,
            keeps=[
                EditSegment(0.0, 3.0, 3.0),
                EditSegment(7.0, 12.0, 5.0),
            ],
        )
        result = render_edit_plan(str(src), plan, str(out))

        self.assertTrue(out.exists())
        self.assertTrue(result.has_video)
        self.assertTrue(result.has_audio)
        self.assertAlmostEqual(result.duration_seconds, 8.0, delta=1.0)
        self.assertEqual(result.keep_segments, [(0.0, 3.0), (7.0, 12.0)])
        self.assertTrue(src.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_render_preserves_audio_stream(self):
        src = self.temp_dir / "source.mp4"
        _make_video(str(src), duration=10.0, with_audio=True)
        out_dir = self.temp_dir / "Y_FINAL" / "job3"
        out = out_dir / RENDERED_FILENAME

        plan = _make_plan(
            job_id="job3",
            source_video=str(src),
            source_duration=10.0,
            keeps=[EditSegment(1.0, 4.0, 3.0)],
        )
        result = render_edit_plan(str(src), plan, str(out))

        self.assertTrue(result.has_audio)
        self.assertEqual(result.audio_codec, "aac")
        self.assertEqual(result.video_codec, "h264")

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_render_video_only_source(self):
        src = self.temp_dir / "source.mp4"
        _make_video(str(src), duration=10.0, with_audio=False)
        out_dir = self.temp_dir / "Y_FINAL" / "job4"
        out = out_dir / RENDERED_FILENAME

        plan = _make_plan(
            job_id="job4",
            source_video=str(src),
            source_duration=10.0,
            keeps=[EditSegment(0.0, 5.0, 5.0)],
        )
        result = render_edit_plan(str(src), plan, str(out))

        self.assertTrue(out.exists())
        self.assertTrue(result.has_video)
        self.assertFalse(result.has_audio)
        self.assertAlmostEqual(result.duration_seconds, 5.0, delta=1.0)
        self.assertTrue(src.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_render_output_under_y_final_job_dir(self):
        src = self.temp_dir / "source.mp4"
        _make_video(str(src), duration=10.0, with_audio=True)
        out_dir = self.temp_dir / "Y_FINAL" / "phase2_test_video_3c88e70e7c7d"
        out = out_dir / RENDERED_FILENAME

        plan = _make_plan(
            job_id="phase2_test_video_3c88e70e7c7d",
            source_video=str(src),
            source_duration=10.0,
            keeps=[EditSegment(0.0, 3.0, 3.0)],
        )
        result = render_edit_plan(str(src), plan, str(out))

        self.assertTrue(out.exists())
        self.assertIn("Y_FINAL", result.output_path)
        self.assertIn("phase2_test_video_3c88e70e7c7d", result.output_path)
        self.assertTrue(result.has_video)


class TestRenderEditPlanErrors(unittest.TestCase):
    """Error-path and safety tests (FFmpeg mocked)."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.src = self.temp_dir / "source.mp4"
        _make_video(str(self.src), duration=10.0, with_audio=True)
        self.out_dir = self.temp_dir / "Y_FINAL" / "job1"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.out = self.out_dir / RENDERED_FILENAME
        self.plan = _make_plan(
            job_id="job1",
            source_video=str(self.src),
            source_duration=10.0,
            keeps=[EditSegment(2.0, 7.0, 5.0)],
        )

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _temp_leftovers(self):
        return [
            f for f in os.listdir(self.out_dir)
            if f.startswith(".render_tmp_")
        ]

    def test_empty_keep_plan_refused(self):
        empty_plan = _make_plan(
            job_id="job1",
            source_video=str(self.src),
            source_duration=10.0,
            keeps=[],
        )
        with self.assertRaises(RenderError) as ctx:
            render_edit_plan(str(self.src), empty_plan, str(self.out))
        self.assertIn("no keep segments", str(ctx.exception))
        self.assertFalse(self.out.exists())

    def test_none_plan_refused(self):
        with self.assertRaises(RenderError):
            render_edit_plan(str(self.src), None, str(self.out))

    def test_missing_source(self):
        missing = self.temp_dir / "does_not_exist.mp4"
        with self.assertRaises(RenderError) as ctx:
            render_edit_plan(str(missing), self.plan, str(self.out))
        self.assertIn("not found", str(ctx.exception))

    def test_invalid_output_same_as_source(self):
        with self.assertRaises(RenderError) as ctx:
            render_edit_plan(str(self.src), self.plan, str(self.src))
        self.assertIn("same as the source file", str(ctx.exception))

    def test_output_in_source_directory_refused(self):
        bad_out = self.src.parent / RENDERED_FILENAME
        with self.assertRaises(RenderError) as ctx:
            render_edit_plan(str(self.src), self.plan, str(bad_out))
        self.assertIn("source directory", str(ctx.exception))

    def test_existing_output_not_overwritten(self):
        self.out.write_bytes(b"pre-existing output")
        with self.assertRaises(RenderError) as ctx:
            render_edit_plan(str(self.src), self.plan, str(self.out))
        self.assertIn("already exists", str(ctx.exception))
        self.assertEqual(self.out.read_bytes(), b"pre-existing output")

    @patch("render.subprocess.run", new_callable=_FakeFFmpegRunner, render_fail=True)
    def test_ffmpeg_failure_cleanup(self, fake_run):
        with self.assertRaises(RenderError) as ctx:
            render_edit_plan(str(self.src), self.plan, str(self.out))
        self.assertIn("FFmpeg failed", str(ctx.exception))
        self.assertFalse(self.out.exists())
        self.assertEqual(self._temp_leftovers(), [])

    @patch("render.subprocess.run", new_callable=_FakeFFmpegRunner, probe_fail=True)
    def test_ffprobe_validation_failure_cleanup(self, fake_run):
        with self.assertRaises(RenderError) as ctx:
            render_edit_plan(str(self.src), self.plan, str(self.out))
        self.assertIn("FFprobe validation failed", str(ctx.exception))
        self.assertFalse(self.out.exists())
        self.assertEqual(self._temp_leftovers(), [])

    @patch("render.subprocess.run", new_callable=_FakeFFmpegRunner, probe_no_video=True)
    def test_validation_no_video_stream(self, fake_run):
        with self.assertRaises(RenderError) as ctx:
            render_edit_plan(str(self.src), self.plan, str(self.out))
        self.assertIn("no video stream", str(ctx.exception))
        self.assertFalse(self.out.exists())

    def test_validate_nonexistent_output(self):
        from render import _validate_rendered_output
        with self.assertRaises(RenderError):
            _validate_rendered_output("ffprobe", str(self.temp_dir / "nope.mp4"), 5.0)

    def test_validate_empty_output(self):
        from render import _validate_rendered_output
        empty = self.temp_dir / "empty.mp4"
        empty.write_bytes(b"")
        with self.assertRaises(RenderError):
            _validate_rendered_output("ffprobe", str(empty), 5.0)

    def test_ffmpeg_not_found(self):
        with patch("render.check_ffmpeg_available", side_effect=FFmpegNotFoundError("no ffmpeg")):
            with self.assertRaises(FFmpegNotFoundError):
                render_edit_plan(str(self.src), self.plan, str(self.out))


class TestRenderEditPlanUnit(unittest.TestCase):
    """Pure unit tests for helper functions."""

    def test_safe_float(self):
        from render import _safe_float
        self.assertEqual(_safe_float("5.5"), 5.5)
        self.assertIsNone(_safe_float(None))
        self.assertIsNone(_safe_float("not-a-number"))

    def test_build_filter_complex_single(self):
        from render import _build_filter_complex
        keeps = [EditSegment(2.0, 7.0, 5.0)]
        graph = _build_filter_complex(keeps, has_audio=True)
        self.assertIn("trim=start=2.0:end=7.0", graph)
        self.assertIn("setpts=PTS-STARTPTS", graph)
        self.assertIn("concat=n=1:v=1:a=0[v]", graph)
        self.assertIn("concat=n=1:v=0:a=1[a]", graph)

    def test_build_filter_complex_video_only(self):
        from render import _build_filter_complex
        keeps = [EditSegment(0.0, 3.0, 3.0), EditSegment(5.0, 10.0, 5.0)]
        graph = _build_filter_complex(keeps, has_audio=False)
        self.assertNotIn("atrim", graph)
        self.assertNotIn("[a]", graph)
        self.assertIn("concat=n=2:v=1:a=0[v]", graph)


# ---------------------------------------------------------------------------
# Phase 4.1.2 - Cut-boundary and A/V synchronization baseline tests.
#
# These tests render synthetic media (never real footage) into temporary
# directories and measure whether rendered keep segments start/end at the
# expected boundaries and whether audio/video stay synchronized across cuts.
#
# They are intentionally baseline/revealing tests: they report the current
# rendering behavior and do not require any production change to run.
# ---------------------------------------------------------------------------

# Synthetic source: 8 seconds, 30 fps, 320x240, four 2-second regions.
# Each region has a distinct solid color and a distinct audio tone so that
# rendered boundaries and A/V alignment can be measured reliably.
_REGIONS = [
    # (start, end, name, rgb, tone_hz)
    (0.0, 2.0, "red", (255, 0, 0), 220),
    (2.0, 4.0, "green", (0, 255, 0), 440),
    (4.0, 6.0, "blue", (0, 0, 255), 880),
    (6.0, 8.0, "yellow", (255, 255, 0), 1760),
]

_SOURCE_FPS = 30
_SOURCE_SIZE = "320x240"
_SOURCE_DURATION = 8.0
_SOURCE_SAMPLE_RATE = 48000
# One frame at 30 fps is the natural boundary tolerance.
_FRAME_TOLERANCE = 1.0 / _SOURCE_FPS


def _region_for_time(t):
    """Return (name, rgb, tone_hz) for the source region covering time t."""
    for start, end, name, rgb, freq in _REGIONS:
        if start <= t < end:
            return (name, rgb, freq)
    return (None, None, None)


def _make_color_tone_source(path):
    """Generate an 8s synthetic video with colored regions + matching tones.

    Regions:
        0-2s   red    / 220 Hz
        2-4s   green  / 440 Hz
        4-6s   blue   / 880 Hz
        6-8s   yellow / 1760 Hz
    """
    cmd = [
        "ffmpeg", "-y", "-nostdin",
        "-f", "lavfi", "-i",
        f"color=c=red:size={_SOURCE_SIZE}:rate={_SOURCE_FPS}:duration=2",
        "-f", "lavfi", "-i",
        f"color=c=green:size={_SOURCE_SIZE}:rate={_SOURCE_FPS}:duration=2",
        "-f", "lavfi", "-i",
        f"color=c=blue:size={_SOURCE_SIZE}:rate={_SOURCE_FPS}:duration=2",
        "-f", "lavfi", "-i",
        f"color=c=yellow:size={_SOURCE_SIZE}:rate={_SOURCE_FPS}:duration=2",
        "-f", "lavfi", "-i", f"sine=f=220:d=2:r={_SOURCE_SAMPLE_RATE}",
        "-f", "lavfi", "-i", f"sine=f=440:d=2:r={_SOURCE_SAMPLE_RATE}",
        "-f", "lavfi", "-i", f"sine=f=880:d=2:r={_SOURCE_SAMPLE_RATE}",
        "-f", "lavfi", "-i", f"sine=f=1760:d=2:r={_SOURCE_SAMPLE_RATE}",
        "-filter_complex",
        "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v];"
        "[4:a][5:a][6:a][7:a]concat=n=4:v=0:a=1[a]",
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-c:a", "aac", "-shortest",
        "-movflags", "+faststart",
        path,
    ]
    subprocess.run(cmd, capture_output=True, check=True)


def _frame_at(path, timestamp, width=320, height=240):
    """Decode one video frame at *timestamp* (accurate, output-seeking)."""
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin",
        "-i", path,
        "-ss", str(timestamp),
        "-frames:v", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    return result.stdout


def _dominant_region(data, width, height):
    """Classify a raw RGB frame by the region color it most resembles."""
    votes = {name: 0 for _, _, name, _, _ in _REGIONS}
    step = 16
    for y in range(0, height, step):
        for x in range(0, width, step):
            idx = (y * width + x) * 3
            if idx + 2 >= len(data):
                continue
            r, g, b = data[idx], data[idx + 1], data[idx + 2]
            best = min(
                _REGIONS,
                key=lambda reg: (r - reg[3][0]) ** 2 + (g - reg[3][1]) ** 2 + (b - reg[3][2]) ** 2,
            )
            votes[best[2]] += 1
    return max(votes, key=votes.get)


def _dominant_region_long(data, width, height):
    """Classify a raw RGB frame by the long region color it most resembles."""
    votes = {name: 0 for _, _, name, _, _ in _LONG_REGIONS}
    step = 16
    for y in range(0, height, step):
        for x in range(0, width, step):
            idx = (y * width + x) * 3
            if idx + 2 >= len(data):
                continue
            r, g, b = data[idx], data[idx + 1], data[idx + 2]
            best = min(
                _LONG_REGIONS,
                key=lambda reg: (r - reg[3][0]) ** 2 + (g - reg[3][1]) ** 2 + (b - reg[3][2]) ** 2,
            )
            votes[best[2]] += 1
    return max(votes, key=votes.get)


def _audio_window(path, timestamp, window=0.2):
    """Decode a short mono f32le audio window starting at *timestamp*."""
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin",
        "-i", path,
        "-ss", str(timestamp),
        "-t", str(window),
        "-f", "f32le", "-ac", "1", "-ar", str(_SOURCE_SAMPLE_RATE),
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    n = len(result.stdout) // 4
    return struct.unpack(f"<{n}f", result.stdout[:n * 4])


def _goertzel_power(samples, sample_rate, freq):
    """Return the Goertzel power of *samples* at *freq* (dependency-free)."""
    n = len(samples)
    if n == 0:
        return 0.0
    k = round(n * freq / sample_rate)
    omega = 2.0 * math.pi * k / n
    coeff = 2.0 * math.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for x in samples:
        s = x + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    return s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2


def _detect_tone(samples, sample_rate):
    """Return the tone frequency (Hz) most present in *samples*."""
    freqs = [freq for _, _, _, _, freq in _REGIONS]
    powers = {f: _goertzel_power(samples, sample_rate, f) for f in freqs}
    return max(powers, key=powers.get)


def _detect_tone_long(samples, sample_rate):
    """Return the tone frequency (Hz) most present in *samples* using long regions."""
    freqs = [freq for _, _, _, _, freq in _LONG_REGIONS]
    powers = {f: _goertzel_power(samples, sample_rate, f) for f in freqs}
    return max(powers, key=powers.get)


def _tone_for_region_name(name):
    for _, _, region_name, _, freq in _REGIONS:
        if region_name == name:
            return freq
    return None


def _make_plan_from_keeps(keeps, job_id="job", source_duration=_SOURCE_DURATION):
    """Build an EditPlan whose keeps are the given (start, end) intervals."""
    segs = [EditSegment(s, e, round(e - s, 6)) for s, e in keeps]
    kept = round(sum(e - s for s, e in keeps), 6)
    return EditPlan(
        job_id=job_id,
        source_video="source.mp4",
        source_duration=source_duration,
        removals=[],
        keeps=segs,
        removed_duration=0.0,
        kept_duration=kept,
        removal_count=0,
        review_complete=True,
    )


def _render_plan(src, plan, out):
    """Render *plan* from *src* to *out* and return the RenderResult."""
    return render_edit_plan(str(src), plan, str(out))


class TestColorToneSource(unittest.TestCase):
    """Verify the synthetic source media has the intended regions/tones."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_source_has_colored_regions(self):
        src = self.temp_dir / "source.mp4"
        _make_color_tone_source(str(src))

        checks = [
            (0.5, "red"),
            (2.5, "green"),
            (4.5, "blue"),
            (6.5, "yellow"),
        ]
        for timestamp, expected in checks:
            data = _frame_at(str(src), timestamp)
            self.assertEqual(_dominant_region(data, 320, 240), expected,
                             f"frame at {timestamp}s should be {expected}")

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_source_has_matching_tones(self):  # noqa: D401 - helper-style test
        src = self.temp_dir / "source.mp4"
        _make_color_tone_source(str(src))

        checks = [
            (0.5, 220),
            (2.5, 440),
            (4.5, 880),
            (6.5, 1760),
        ]
        for timestamp, expected_freq in checks:
            samples = _audio_window(str(src), timestamp, window=0.3)
            detected = _detect_tone(samples, _SOURCE_SAMPLE_RATE)
            self.assertEqual(detected, expected_freq,
                             f"audio at {timestamp}s should be {expected_freq}Hz")


class TestRenderVideoBoundaries(unittest.TestCase):
    """Measure rendered video cut boundaries against expected regions."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _src_out(self):
        src = self.temp_dir / "source.mp4"
        _make_color_tone_source(str(src))
        out_dir = self.temp_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "edited_video.mp4"
        return src, out

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_single_keep_segment_boundaries(self):
        src, out = self._src_out()
        plan = _make_plan_from_keeps([(2.0, 4.0)])  # green region only
        result = _render_plan(src, plan, out)

        self.assertTrue(out.exists())
        self.assertAlmostEqual(result.duration_seconds, 2.0, delta=_FRAME_TOLERANCE)

        # Entire output should be green.
        for t in (0.25, 0.75, 1.25, 1.75):
            data = _frame_at(str(out), t)
            self.assertEqual(_dominant_region(data, 320, 240), "green",
                             f"output at {t}s should be green")

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_multiple_keeps_in_correct_order(self):
        src, out = self._src_out()
        plan = _make_plan_from_keeps([(0.0, 2.0), (4.0, 6.0)])  # red, then blue
        result = _render_plan(src, plan, out)

        self.assertTrue(out.exists())
        self.assertAlmostEqual(result.duration_seconds, 4.0, delta=_FRAME_TOLERANCE)

        # First kept segment: red. Second kept segment: blue.
        data = _frame_at(str(out), 0.5)
        self.assertEqual(_dominant_region(data, 320, 240), "red")
        data = _frame_at(str(out), 2.5)
        self.assertEqual(_dominant_region(data, 320, 240), "blue")

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_removed_regions_are_absent(self):
        src, out = self._src_out()
        plan = _make_plan_from_keeps([(0.0, 2.0), (6.0, 8.0)])  # red, then yellow
        result = _render_plan(src, plan, out)

        self.assertTrue(out.exists())
        self.assertAlmostEqual(result.duration_seconds, 4.0, delta=_FRAME_TOLERANCE)

        data = _frame_at(str(out), 0.5)
        self.assertEqual(_dominant_region(data, 320, 240), "red")
        data = _frame_at(str(out), 2.5)
        self.assertEqual(_dominant_region(data, 320, 240), "yellow")

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_boundary_near_frame_edges(self):
        src, out = self._src_out()
        # 1s and 3s are exact frame boundaries at 30 fps; 1.5s/3.5s are mid-frame.
        plan = _make_plan_from_keeps([(1.0, 3.0)])  # red(1-2s) + green(2-3s)
        result = _render_plan(src, plan, out)

        self.assertAlmostEqual(result.duration_seconds, 2.0, delta=_FRAME_TOLERANCE)
        # 0.5s into output == source 1.5s -> red; 1.5s into output == source 2.5s -> green.
        self.assertEqual(_dominant_region(_frame_at(str(out), 0.5), 320, 240), "red")
        self.assertEqual(_dominant_region(_frame_at(str(out), 1.5), 320, 240), "green")

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_consecutive_keep_segments_no_gap(self):
        src, out = self._src_out()
        plan = _make_plan_from_keeps([(0.0, 2.0), (2.0, 4.0)])  # red then green, contiguous
        result = _render_plan(src, plan, out)

        self.assertAlmostEqual(result.duration_seconds, 4.0, delta=_FRAME_TOLERANCE)
        self.assertEqual(_dominant_region(_frame_at(str(out), 1.5), 320, 240), "red")
        self.assertEqual(_dominant_region(_frame_at(str(out), 2.5), 320, 240), "green")

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_short_segment_renders(self):
        src, out = self._src_out()
        plan = _make_plan_from_keeps([(2.0, 2.5)])  # 0.5s green
        result = _render_plan(src, plan, out)

        self.assertTrue(out.exists())
        self.assertAlmostEqual(result.duration_seconds, 0.5, delta=_FRAME_TOLERANCE)
        self.assertEqual(_dominant_region(_frame_at(str(out), 0.25), 320, 240), "green")


class TestRenderAudioBoundariesAndSync(unittest.TestCase):
    """Measure rendered audio boundaries and A/V synchronization."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _src_out(self):
        src = self.temp_dir / "source.mp4"
        _make_color_tone_source(str(src))
        out_dir = self.temp_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "edited_video.mp4"
        return src, out

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_audio_region_matches_video_region(self):
        src, out = self._src_out()
        plan = _make_plan_from_keeps([(0.0, 2.0), (4.0, 6.0)])  # red/220, then blue/880
        result = _render_plan(src, plan, out)

        # Output 0-2s should be red video + 220 Hz audio.
        self.assertEqual(_dominant_region(_frame_at(str(out), 0.5), 320, 240), "red")
        self.assertEqual(_detect_tone(_audio_window(str(out), 0.5, 0.3), _SOURCE_SAMPLE_RATE), 220)

        # Output 2-4s should be blue video + 880 Hz audio.
        self.assertEqual(_dominant_region(_frame_at(str(out), 2.5), 320, 240), "blue")
        self.assertEqual(_detect_tone(_audio_window(str(out), 2.5, 0.3), _SOURCE_SAMPLE_RATE), 880)

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_sync_across_concatenation_boundary(self):
        src, out = self._src_out()
        plan = _make_plan_from_keeps([(0.0, 2.0), (2.0, 4.0)])  # red/220 then green/440
        result = _render_plan(src, plan, out)

        # Just before the cut (output ~1.9s): red video + 220 Hz audio.
        self.assertEqual(_dominant_region(_frame_at(str(out), 1.9), 320, 240), "red")
        self.assertEqual(_detect_tone(_audio_window(str(out), 1.9, 0.2), _SOURCE_SAMPLE_RATE), 220)

        # Just after the cut (output ~2.1s): green video + 440 Hz audio.
        self.assertEqual(_dominant_region(_frame_at(str(out), 2.1), 320, 240), "green")
        self.assertEqual(_detect_tone(_audio_window(str(out), 2.1, 0.2), _SOURCE_SAMPLE_RATE), 440)

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_sync_across_multiple_cuts(self):
        src, out = self._src_out()
        plan = _make_plan_from_keeps([(0.0, 2.0), (4.0, 6.0)])  # red/220 ... blue/880
        result = _render_plan(src, plan, out)

        checks = [
            (0.5, "red", 220),
            (2.5, "blue", 880),
        ]
        for t, expected_color, expected_freq in checks:
            self.assertEqual(_dominant_region(_frame_at(str(out), t), 320, 240), expected_color,
                             f"video at {t}s should be {expected_color}")
            self.assertEqual(_detect_tone(_audio_window(str(out), t, 0.3), _SOURCE_SAMPLE_RATE), expected_freq,
                             f"audio at {t}s should be {expected_freq}Hz")


# ---------------------------------------------------------------------------
# Phase 4.1.3 - Stream-level render validation tests.
#
# These tests use mocked FFmpeg/FFprobe calls to exercise the stream-level
# validation added to src/render.py. No real media is rendered and no real
# pipeline is executed.
# ---------------------------------------------------------------------------

class _ValidationFakeRunner:
    """Fake subprocess.run for stream-validation unit tests.

    The first ffprobe call probes the source (controls whether audio exists);
    subsequent ffprobe calls probe the rendered output and return the supplied
    ffprobe data. The ffmpeg call writes a dummy (non-empty) output file so
    file-existence and non-emptiness checks pass.
    """

    def __init__(
        self,
        output_ffprobe_data: dict,
        *,
        source_has_audio: bool = True,
        ffmpeg_fail: bool = False,
        probe_fail: bool = False,
    ) -> None:
        self.output_ffprobe_data = output_ffprobe_data
        self.source_has_audio = source_has_audio
        self.ffmpeg_fail = ffmpeg_fail
        self.probe_fail = probe_fail
        self.calls = []
        self._ffprobe_calls = 0

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        cmd = list(cmd)
        exe = os.path.basename(cmd[0])
        if "-version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if exe == "ffprobe":
            self._ffprobe_calls += 1
            if self.probe_fail and self._ffprobe_calls > 1:
                return subprocess.CompletedProcess(cmd, 1, "", "ffprobe failed")
            if self._ffprobe_calls == 1:
                streams = [{"codec_type": "video"}]
                if self.source_has_audio:
                    streams.append({"codec_type": "audio", "sample_rate": "48000"})
                data = {"format": {"duration": "10.0"}, "streams": streams}
            else:
                data = self.output_ffprobe_data
            return subprocess.CompletedProcess(cmd, 0, json.dumps(data), "")
        if exe == "ffmpeg":
            if self.ffmpeg_fail:
                return subprocess.CompletedProcess(cmd, 1, "", "ffmpeg failed")
            out_path = cmd[-1]
            try:
                with open(out_path, "wb") as f:
                    f.write(b"\x00\x00\x00\x00fake-render-output")
            except OSError:
                pass
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")


class TestRenderStreamValidation(unittest.TestCase):
    """Unit tests for stream-level output validation in src/render.py."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.src_dir = self.temp_dir / "src"
        self.src_dir.mkdir(parents=True, exist_ok=True)
        self.src = self.src_dir / "source.mp4"
        _make_video(str(self.src), duration=10.0, with_audio=True)
        self.out_dir = self.temp_dir / "out"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.out = self.out_dir / "edited_video.mp4"
        self.plan = _make_plan(
            job_id="job1",
            source_video=str(self.src),
            source_duration=10.0,
            keeps=[EditSegment(2.0, 7.0, 5.0)],
        )

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _render_with(self, runner: _ValidationFakeRunner):
        with patch("render.subprocess.run", new_callable=lambda: runner):
            return render_edit_plan(str(self.src), self.plan, str(self.out))

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_valid_video_and_audio_stream_duration(self):
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000"},
            ],
        }
        result = self._render_with(_ValidationFakeRunner(data))
        self.assertTrue(self.out.exists())
        self.assertEqual(result.keep_segments, [(2.0, 7.0)])

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_video_duration_mismatch_rejected(self):
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "8.0", "r_frame_rate": "30/1"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000"},
            ],
        }
        with self.assertRaises(RenderError) as ctx:
            self._render_with(_ValidationFakeRunner(data))
        self.assertIn("Video stream duration", str(ctx.exception))
        self.assertFalse(self.out.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_valid_audio_stream_duration(self):
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000"},
            ],
        }
        result = self._render_with(_ValidationFakeRunner(data))
        self.assertTrue(result.has_audio)

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_audio_duration_mismatch_rejected(self):
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "9.0", "sample_rate": "48000"},
            ],
        }
        with self.assertRaises(RenderError) as ctx:
            self._render_with(_ValidationFakeRunner(data))
        self.assertIn("Audio stream duration", str(ctx.exception))
        self.assertFalse(self.out.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_video_only_output_passes(self):
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1"},
            ],
        }
        runner = _ValidationFakeRunner(data, source_has_audio=False)
        result = self._render_with(runner)
        self.assertTrue(result.has_video)
        self.assertFalse(result.has_audio)

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_missing_stream_duration_falls_back_to_container(self):
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264"},
                {"codec_type": "audio", "codec_name": "aac"},
            ],
        }
        result = self._render_with(_ValidationFakeRunner(data))
        self.assertTrue(self.out.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_no_duration_metadata_anywhere_rejected(self):
        data = {
            "format": {},
            "streams": [
                {"codec_type": "video", "codec_name": "h264"},
                {"codec_type": "audio", "codec_name": "aac"},
            ],
        }
        with self.assertRaises(RenderError) as ctx:
            self._render_with(_ValidationFakeRunner(data))
        self.assertIn("Could not determine duration", str(ctx.exception))

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_output_without_video_stream_rejected(self):
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000"},
            ],
        }
        with self.assertRaises(RenderError) as ctx:
            self._render_with(_ValidationFakeRunner(data))
        self.assertIn("no video stream", str(ctx.exception))

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_ffprobe_failure_rejected(self):
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000"},
            ],
        }
        runner = _ValidationFakeRunner(data, probe_fail=True)
        with self.assertRaises(RenderError) as ctx:
            self._render_with(runner)
        self.assertIn("FFprobe validation failed", str(ctx.exception))

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_render_returns_result_on_success(self):
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000"},
            ],
        }
        result = self._render_with(_ValidationFakeRunner(data))
        self.assertIsInstance(result, RenderResult)
        self.assertEqual(result.job_id, "job1")
        self.assertEqual(result.kept_duration, 5.0)
        self.assertTrue(result.has_video)
        self.assertTrue(result.has_audio)
        self.assertEqual(result.video_codec, "h264")
        self.assertEqual(result.audio_codec, "aac")

    # --- Phase 4.1.4: A/V timestamp alignment validation tests -----------

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_synchronized_video_and_audio_streams(self):
        """Synchronized A/V streams (same start time) should pass validation."""
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1", "start_time": "0.0"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000", "start_time": "0.0"},
            ],
        }
        result = self._render_with(_ValidationFakeRunner(data))
        self.assertTrue(self.out.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_significant_start_time_offset_rejected(self):
        """Significant A/V start-time offset should be rejected."""
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1", "start_time": "0.0"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000", "start_time": "0.5"},
            ],
        }
        with self.assertRaises(RenderError) as ctx:
            self._render_with(_ValidationFakeRunner(data))
        self.assertIn("Audio/video start-time offset", str(ctx.exception))
        self.assertFalse(self.out.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_small_offset_within_tolerance_accepted(self):
        """Small A/V start-time offset within tolerance should be accepted."""
        # Offset of 0.05s is within the 0.10s tolerance
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1", "start_time": "0.0"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000", "start_time": "0.05"},
            ],
        }
        result = self._render_with(_ValidationFakeRunner(data))
        self.assertTrue(self.out.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_missing_audio_stream_skips_alignment_check(self):
        """Video-only output should skip A/V alignment check."""
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1", "start_time": "0.0"},
            ],
        }
        runner = _ValidationFakeRunner(data, source_has_audio=False)
        result = self._render_with(runner)
        self.assertTrue(self.out.exists())
        self.assertFalse(result.has_audio)

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_missing_video_start_time_skips_alignment_check(self):
        """Missing video start_time should skip A/V alignment check (fallback)."""
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000", "start_time": "0.0"},
            ],
        }
        result = self._render_with(_ValidationFakeRunner(data))
        self.assertTrue(self.out.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_missing_audio_start_time_skips_alignment_check(self):
        """Missing audio start_time should skip A/V alignment check (fallback)."""
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1", "start_time": "0.0"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000"},
            ],
        }
        result = self._render_with(_ValidationFakeRunner(data))
        self.assertTrue(self.out.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_invalid_start_time_metadata_skips_alignment_check(self):
        """Invalid (non-numeric) start_time should skip A/V alignment check (fallback)."""
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1", "start_time": "N/A"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000", "start_time": "0.0"},
            ],
        }
        result = self._render_with(_ValidationFakeRunner(data))
        self.assertTrue(self.out.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_existing_duration_validation_unaffected(self):
        """Existing duration validation behavior should be unaffected by A/V alignment check."""
        # Video duration mismatch should still be caught
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "8.0", "r_frame_rate": "30/1", "start_time": "0.0"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000", "start_time": "0.0"},
            ],
        }
        with self.assertRaises(RenderError) as ctx:
            self._render_with(_ValidationFakeRunner(data))
        self.assertIn("Video stream duration", str(ctx.exception))
        self.assertFalse(self.out.exists())

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_ffprobe_failure_still_handled_appropriately(self):
        """FFprobe failures should still be handled appropriately with A/V check."""
        data = {
            "format": {"duration": "5.0"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "5.0", "r_frame_rate": "30/1", "start_time": "0.0"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "5.0", "sample_rate": "48000", "start_time": "0.0"},
            ],
        }
        runner = _ValidationFakeRunner(data, probe_fail=True)
        with self.assertRaises(RenderError) as ctx:
            self._render_with(runner)
        self.assertIn("FFprobe validation failed", str(ctx.exception))
        self.assertFalse(self.out.exists())


# ---------------------------------------------------------------------------
# Phase 4.1.4 - Long-duration A/V drift and synchronization tests.
#
# These tests use longer synthetic media to investigate whether A/V
# synchronization drifts over longer rendered videos, particularly after
# multiple cuts and concatenation.
# ---------------------------------------------------------------------------

# Longer synthetic source: 30 seconds, 30 fps, 320x240, fifteen 2-second regions.
# Each region has a distinct solid color and a distinct audio tone so that
# rendered boundaries and A/V alignment can be measured reliably over long durations.
_LONG_REGIONS = [
    # (start, end, name, rgb, tone_hz)
    # RGB values match what FFmpeg's lavfi color= produces
    (0.0, 2.0, "red", (253, 0, 0), 220),
    (2.0, 4.0, "orange", (254, 164, 0), 262),
    (4.0, 6.0, "yellow", (253, 253, 0), 311),
    (6.0, 8.0, "green", (0, 127, 0), 370),
    (8.0, 10.0, "cyan", (0, 255, 255), 440),
    (10.0, 12.0, "blue", (0, 0, 254), 523),
    (12.0, 14.0, "purple", (127, 0, 126), 622),
    (14.0, 16.0, "magenta", (254, 0, 253), 740),
    (16.0, 18.0, "pink", (254, 190, 200), 880),
    (18.0, 20.0, "brown", (165, 42, 42), 1047),
    (20.0, 22.0, "white", (255, 255, 255), 1245),
    (22.0, 24.0, "gray", (128, 128, 128), 1480),
    (24.0, 26.0, "black", (0, 0, 0), 1760),
    (26.0, 28.0, "navy", (0, 0, 127), 2093),
    (28.0, 30.0, "teal", (0, 126, 127), 2489),
]

_LONG_SOURCE_FPS = 30
_LONG_SOURCE_SIZE = "320x240"
_LONG_SOURCE_DURATION = 30.0
_LONG_SOURCE_SAMPLE_RATE = 48000
_LONG_FRAME_TOLERANCE = 1.0 / _LONG_SOURCE_FPS


def _make_long_color_tone_source(path):
    """Generate a 30s synthetic video with colored regions + matching tones.

    Regions (2s each):
        0-2s   red       / 220 Hz
        2-4s   orange    / 262 Hz
        4-6s   yellow    / 311 Hz
        6-8s   green     / 370 Hz
        8-10s  cyan      / 440 Hz
        10-12s blue      / 523 Hz
        12-14s purple    / 622 Hz
        14-16s magenta   / 740 Hz
        16-18s pink      / 880 Hz
        18-20s brown     / 1047 Hz
        20-22s white     / 1245 Hz
        22-24s gray      / 1480 Hz
        24-26s black     / 1760 Hz
        26-28s navy      / 2093 Hz
        28-30s teal      / 2489 Hz
    """
    # Build video inputs (15 color regions)
    video_inputs = []
    for _, _, name, rgb, _ in _LONG_REGIONS:
        video_inputs.extend([
            "-f", "lavfi", "-i",
            f"color=c={name}:size={_LONG_SOURCE_SIZE}:rate={_LONG_SOURCE_FPS}:duration=2"
        ])

    # Build audio inputs (15 tones)
    audio_inputs = []
    for _, _, _, _, freq in _LONG_REGIONS:
        audio_inputs.extend([
            "-f", "lavfi", "-i",
            f"sine=f={freq}:d=2:r={_LONG_SOURCE_SAMPLE_RATE}"
        ])

    # Build filter complex: concat all video, concat all audio
    video_concat = "[0:v]"
    for i in range(1, 15):
        video_concat += f"[{i}:v]"
    video_concat += f"concat=n=15:v=1:a=0[v]"

    audio_concat = "[15:a]"
    for i in range(16, 30):
        audio_concat += f"[{i}:a]"
    audio_concat += f"concat=n=15:v=0:a=1[a]"

    cmd = [
        "ffmpeg", "-y", "-nostdin",
        *video_inputs,
        *audio_inputs,
        "-filter_complex",
        f"{video_concat};{audio_concat}",
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-c:a", "aac", "-shortest",
        "-movflags", "+faststart",
        path,
    ]
    subprocess.run(cmd, capture_output=True, check=True)


def _long_region_for_time(t):
    """Return (name, rgb, tone_hz) for the source region covering time t."""
    for start, end, name, rgb, freq in _LONG_REGIONS:
        if start <= t < end:
            return (name, rgb, freq)
    return (None, None, None)


class TestLongDurationAVDrift(unittest.TestCase):
    """Test A/V synchronization over long durations with many cuts."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _src_out(self):
        src = self.temp_dir / "source.mp4"
        _make_long_color_tone_source(str(src))
        out_dir = self.temp_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "edited_video.mp4"
        return src, out

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_long_duration_sync_at_multiple_points(self):
        """Test A/V sync at multiple points throughout a long render (no cuts)."""
        src, out = self._src_out()
        # Keep the entire 30s source
        keeps = [(0.0, 30.0)]
        segs = [EditSegment(s, e, round(e - s, 6)) for s, e in keeps]
        kept = round(sum(e - s for s, e in keeps), 6)
        plan = EditPlan(
            job_id="job_long",
            source_video="source.mp4",
            source_duration=_LONG_SOURCE_DURATION,
            removals=[],
            keeps=segs,
            removed_duration=0.0,
            kept_duration=kept,
            removal_count=0,
            review_complete=True,
        )
        result = _render_plan(src, plan, out)

        self.assertTrue(out.exists())
        self.assertAlmostEqual(result.duration_seconds, 30.0, delta=1.0)

        # Check sync at multiple points: 1s, 5s, 10s, 15s, 20s, 25s, 29s
        check_points = [1.0, 5.0, 10.0, 15.0, 20.0, 25.0, 29.0]
        for t in check_points:
            expected_name, _, expected_freq = _long_region_for_time(t)
            video_region = _dominant_region_long(_frame_at(str(out), t), 320, 240)
            audio_freq = _detect_tone_long(_audio_window(str(out), t, 0.3), _LONG_SOURCE_SAMPLE_RATE)
            self.assertEqual(video_region, expected_name,
                             f"video at {t}s should be {expected_name}, got {video_region}")
            self.assertEqual(audio_freq, expected_freq,
                             f"audio at {t}s should be {expected_freq}Hz, got {audio_freq}Hz")

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_many_cuts_sync_throughout(self):
        """Test A/V sync with many cuts across a long duration."""
        src, out = self._src_out()
        # Keep alternating 2s segments: 0-2, 4-6, 8-10, 12-14, 16-18, 20-22, 24-26, 28-30
        keeps = [(0.0, 2.0), (4.0, 6.0), (8.0, 10.0), (12.0, 14.0),
                 (16.0, 18.0), (20.0, 22.0), (24.0, 26.0), (28.0, 30.0)]
        segs = [EditSegment(s, e, round(e - s, 6)) for s, e in keeps]
        kept = round(sum(e - s for s, e in keeps), 6)
        plan = EditPlan(
            job_id="job_many_cuts",
            source_video="source.mp4",
            source_duration=_LONG_SOURCE_DURATION,
            removals=[],
            keeps=segs,
            removed_duration=0.0,
            kept_duration=kept,
            removal_count=0,
            review_complete=True,
        )
        result = _render_plan(src, plan, out)

        self.assertTrue(out.exists())
        self.assertAlmostEqual(result.duration_seconds, 16.0, delta=1.0)

        # Check sync at multiple points in the output
        # Output 0-2s -> source 0-2s (red/220)
        # Output 2-4s -> source 4-6s (yellow/311)
        # Output 4-6s -> source 8-10s (cyan/440)
        # Output 6-8s -> source 12-14s (purple/622)
        # Output 8-10s -> source 16-18s (pink/880)
        # Output 10-12s -> source 20-22s (white/1245)
        # Output 12-14s -> source 24-26s (black/1760)
        # Output 14-16s -> source 28-30s (teal/2489)
        checks = [
            (0.5, "red", 220),
            (2.5, "yellow", 311),
            (4.5, "cyan", 440),
            (6.5, "purple", 622),
            (8.5, "pink", 880),
            (10.5, "white", 1245),
            (12.5, "black", 1760),
            (14.5, "teal", 2489),
        ]
        for t, expected_color, expected_freq in checks:
            video_region = _dominant_region_long(_frame_at(str(out), t), 320, 240)
            audio_freq = _detect_tone_long(_audio_window(str(out), t, 0.3), _LONG_SOURCE_SAMPLE_RATE)
            self.assertEqual(video_region, expected_color,
                             f"video at {t}s should be {expected_color}, got {video_region}")
            self.assertEqual(audio_freq, expected_freq,
                             f"audio at {t}s should be {expected_freq}Hz, got {audio_freq}Hz")

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_consecutive_short_segments_no_drift(self):
        """Test many consecutive short segments don't accumulate drift."""
        src, out = self._src_out()
        # Keep 15 consecutive 2s segments (entire source, but as separate keeps)
        keeps = [(i*2.0, (i+1)*2.0) for i in range(15)]
        segs = [EditSegment(s, e, round(e - s, 6)) for s, e in keeps]
        kept = round(sum(e - s for s, e in keeps), 6)
        plan = EditPlan(
            job_id="job_consecutive",
            source_video="source.mp4",
            source_duration=_LONG_SOURCE_DURATION,
            removals=[],
            keeps=segs,
            removed_duration=0.0,
            kept_duration=kept,
            removal_count=0,
            review_complete=True,
        )
        result = _render_plan(src, plan, out)

        self.assertTrue(out.exists())
        self.assertAlmostEqual(result.duration_seconds, 30.0, delta=1.0)

        # Check sync at boundaries and midpoints
        check_points = [0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5,
                        16.5, 18.5, 20.5, 22.5, 24.5, 26.5, 28.5]
        for i, t in enumerate(check_points):
            expected_name, _, expected_freq = _long_region_for_time(t)
            video_region = _dominant_region_long(_frame_at(str(out), t), 320, 240)
            audio_freq = _detect_tone_long(_audio_window(str(out), t, 0.3), _LONG_SOURCE_SAMPLE_RATE)
            self.assertEqual(video_region, expected_name,
                             f"video at {t}s should be {expected_name}, got {video_region}")
            self.assertEqual(audio_freq, expected_freq,
                             f"audio at {t}s should be {expected_freq}Hz, got {audio_freq}Hz")

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_sync_at_concatenation_boundaries(self):
        """Test A/V sync precisely at concatenation boundaries."""
        src, out = self._src_out()
        # Create cuts at region boundaries: keep 0-2, 4-6, 8-10 (3 regions with gaps)
        keeps = [(0.0, 2.0), (4.0, 6.0), (8.0, 10.0)]
        segs = [EditSegment(s, e, round(e - s, 6)) for s, e in keeps]
        kept = round(sum(e - s for s, e in keeps), 6)
        plan = EditPlan(
            job_id="job_boundaries",
            source_video="source.mp4",
            source_duration=_LONG_SOURCE_DURATION,
            removals=[],
            keeps=segs,
            removed_duration=0.0,
            kept_duration=kept,
            removal_count=0,
            review_complete=True,
        )
        result = _render_plan(src, plan, out)

        self.assertTrue(out.exists())
        self.assertAlmostEqual(result.duration_seconds, 6.0, delta=1.0)

        # Check just before and after each concatenation boundary
        # Boundary 1: output 2.0s (between red/220 and yellow/311)
        # Boundary 2: output 4.0s (between yellow/311 and cyan/440)
        checks_before = [
            (1.9, "red", 220),
            (3.9, "yellow", 311),
        ]
        checks_after = [
            (2.1, "yellow", 311),
            (4.1, "cyan", 440),
        ]
        for t, expected_color, expected_freq in checks_before:
            video_region = _dominant_region_long(_frame_at(str(out), t), 320, 240)
            audio_freq = _detect_tone_long(_audio_window(str(out), t, 0.1), _LONG_SOURCE_SAMPLE_RATE)
            self.assertEqual(video_region, expected_color,
                             f"video at {t}s (before boundary) should be {expected_color}, got {video_region}")
            self.assertEqual(audio_freq, expected_freq,
                             f"audio at {t}s (before boundary) should be {expected_freq}Hz, got {audio_freq}Hz")
        for t, expected_color, expected_freq in checks_after:
            video_region = _dominant_region_long(_frame_at(str(out), t), 320, 240)
            audio_freq = _detect_tone_long(_audio_window(str(out), t, 0.1), _LONG_SOURCE_SAMPLE_RATE)
            self.assertEqual(video_region, expected_color,
                             f"video at {t}s (after boundary) should be {expected_color}, got {video_region}")
            self.assertEqual(audio_freq, expected_freq,
                             f"audio at {t}s (after boundary) should be {expected_freq}Hz, got {audio_freq}Hz")

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_render_preserves_source_duration_accuracy(self):
        """Test that rendered duration matches expected kept duration accurately."""
        src, _ = self._src_out()
        out_dir = self.temp_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Various keep patterns, check duration accuracy
        test_cases = [
            ([(0.0, 30.0)], 30.0),
            ([(0.0, 10.0)], 10.0),
            ([(5.0, 15.0)], 10.0),
            ([(0.0, 2.0), (4.0, 6.0), (8.0, 10.0)], 6.0),
            ([(0.0, 1.0), (2.0, 3.0), (4.0, 5.0), (6.0, 7.0)], 4.0),
        ]
        for keeps, expected_duration in test_cases:
            with self.subTest(keeps=keeps):
                out_test = out_dir / f"out_{len(list(out_dir.glob('out_*')))}.mp4"
                segs = [EditSegment(s, e, round(e - s, 6)) for s, e in keeps]
                kept = round(sum(e - s for s, e in keeps), 6)
                plan = EditPlan(
                    job_id="job_duration",
                    source_video="source.mp4",
                    source_duration=_LONG_SOURCE_DURATION,
                    removals=[],
                    keeps=segs,
                    removed_duration=0.0,
                    kept_duration=kept,
                    removal_count=0,
                    review_complete=True,
                )
                result = _render_plan(src, plan, out_test)
                self.assertTrue(out_test.exists())
                self.assertAlmostEqual(result.duration_seconds, expected_duration, delta=0.5,
                                       msg=f"Duration mismatch for keeps {keeps}")


# ---------------------------------------------------------------------------
# Phase 4.1.5 - Variable Frame Rate (VFR) rendering reliability tests.
#
# These tests use synthetic VFR media (never real footage) generated in
# temporary directories. A VFR source is produced by taking the long
# color/tone CFR source and dropping frames irregularly while preserving the
# original presentation timestamps (-fps_mode vfr), so the color/audio regions
# stay at their original content times but the frame timing is genuinely
# variable. A second fixture concatenates clips with differing frame rates.
#
# The key regression: with the pre-4.1.5 filtergraph, trim() (whose end is
# exclusive) left a tail gap after the last VFR frame of every keep segment,
# so the concatenated video became progressively shorter than the audio and
# drifted out of A/V sync at cut boundaries. The renderer now pads each
# segment's tail to its exact planned duration.
# ---------------------------------------------------------------------------

# Irregular frame-drop pattern: keep 4 of every 7 frames. Applied with
# -fps_mode vfr so kept frames retain their original PTS (content times
# unchanged, frame intervals become irregular).
_VFR_DROP_SELECT = "not(lt(mod(n,7),3))"


def _make_vfr_long_source(path):
    """Build a VFR version of the long color/tone source (content times intact)."""
    path = str(path)
    cfr = path + ".cfr.mp4"
    _make_long_color_tone_source(cfr)
    cmd = [
        "ffmpeg", "-y", "-nostdin",
        "-i", cfr,
        "-vf", f"select='{_VFR_DROP_SELECT}'",
        "-fps_mode", "vfr",
        "-c:v", "libx264", "-c:a", "copy",
        path,
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    try:
        os.remove(cfr)
    except OSError:
        pass


def _make_mixed_rate_source(path, size="320x240"):
    """Build a video-only source that concatenates 24/30/60 fps clips (VFR)."""
    segs = [("red", 24, 2), ("green", 30, 2), ("blue", 60, 2)]
    inputs = []
    for name, rate, dur in segs:
        inputs += ["-f", "lavfi", "-i",
                   f"color=c={name}:size={size}:rate={rate}:duration={dur}"]
    n = len(segs)
    fc = "".join(f"[{i}:v]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]"
    cmd = [
        "ffmpeg", "-y", "-nostdin",
        *inputs,
        "-filter_complex", fc, "-map", "[v]",
        "-fps_mode", "vfr",
        "-c:v", "libx264", "-an",
        path,
    ]
    subprocess.run(cmd, capture_output=True, check=True)


def _probe_streams(path):
    """Return the parsed ffprobe JSON for *path*."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json",
         str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(r.stdout)


def _video_stream(probe_data):
    for s in probe_data.get("streams", []):
        if s.get("codec_type") == "video":
            return s
    return None


def _audio_stream(probe_data):
    for s in probe_data.get("streams", []):
        if s.get("codec_type") == "audio":
            return s
    return None


def _frame_pts(path, start, count=12):
    """Return the presentation timestamps (seconds) of video frames near *start*."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "frame=pts_time", "-of", "csv=p=0",
         "-read_intervals", f"{start}%+#{count}", str(path)],
        capture_output=True, text=True, check=True,
    )
    return [float(tok) for tok in r.stdout.split() if tok]


class TestVFRRendering(unittest.TestCase):
    """Render synthetic VFR sources and verify duration, sync, and validity."""

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = Path(tempfile.mkdtemp())
        cls.vfr_src = cls.temp_dir / "vfr_source.mp4"
        _make_vfr_long_source(str(cls.vfr_src))
        cls.mixed_src = cls.temp_dir / "mixed_rate.mp4"
        _make_mixed_rate_source(str(cls.mixed_src))

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def _out(self, name):
        out_dir = self.temp_dir / "out" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / "edited_video.mp4"

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_vfr_single_keep_duration_and_streams(self):
        """A single VFR keep renders with correct duration and valid streams."""
        out = self._out("single")
        plan = _make_plan_from_keeps([(0.0, 10.0)], source_duration=30.0)
        result = _render_plan(self.vfr_src, plan, out)

        self.assertTrue(out.exists())
        self.assertTrue(result.has_video)
        self.assertTrue(result.has_audio)
        self.assertAlmostEqual(result.duration_seconds, 10.0, delta=0.5)

        data = _probe_streams(out)
        v = _video_stream(data)
        a = _audio_stream(data)
        self.assertIsNotNone(v)
        self.assertIsNotNone(a)
        self.assertEqual(v.get("codec_name"), "h264")
        self.assertEqual(a.get("codec_name"), "aac")
        # Stream durations must agree with the plan within normal tolerance.
        self.assertAlmostEqual(float(v["duration"]), 10.0, delta=0.5)
        self.assertAlmostEqual(float(a["duration"]), 10.0, delta=1.0)

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_vfr_av_sync_at_cut_boundaries(self):
        """A/V stays in sync at every cut boundary for a VFR source.

        This is the core 4.1.5 regression: the pre-fix renderer drifted the
        video ahead of the audio at each cut because every VFR segment was
        slightly short. Each segment's tail (0.1s before its end) must show
        the correct region color and tone.
        """
        out = self._out("sync")
        keeps = [(0.0, 2.0), (4.0, 6.0), (8.0, 10.0), (12.0, 14.0),
                 (16.0, 18.0), (20.0, 22.0), (24.0, 26.0), (28.0, 30.0)]
        plan = _make_plan_from_keeps(keeps, source_duration=30.0)
        result = _render_plan(self.vfr_src, plan, out)
        self.assertAlmostEqual(result.duration_seconds, 16.0, delta=0.5)

        cumulative = 0.0
        for start, end in keeps:
            seg_len = end - start
            t = cumulative + seg_len - 0.1  # 0.1s before this segment's end
            exp_name, _, exp_freq = _long_region_for_time(end - 0.1)
            video_region = _dominant_region_long(_frame_at(str(out), t), 320, 240)
            audio_freq = _detect_tone_long(
                _audio_window(str(out), t, 0.1), _LONG_SOURCE_SAMPLE_RATE
            )
            self.assertEqual(
                video_region, exp_name,
                f"video at {t:.2f}s (segment ending {end}) should be {exp_name}",
            )
            self.assertEqual(
                audio_freq, exp_freq,
                f"audio at {t:.2f}s (segment ending {end}) should be {exp_freq}Hz",
            )
            cumulative += seg_len

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_vfr_duration_accuracy_many_segments(self):
        """Many VFR segments keep total duration accurate (no accumulated drift)."""
        out = self._out("duration")
        keeps = [(i * 2.0, (i + 1) * 2.0) for i in range(15)]
        plan = _make_plan_from_keeps(keeps, source_duration=30.0)
        result = _render_plan(self.vfr_src, plan, out)

        self.assertTrue(out.exists())
        self.assertAlmostEqual(result.duration_seconds, 30.0, delta=0.5)
        data = _probe_streams(out)
        v = _video_stream(data)
        # The video stream itself must span the full planned duration; the
        # pre-fix renderer produced a video stream ~0.6s short here and failed
        # validation outright.
        self.assertAlmostEqual(float(v["duration"]), 30.0, delta=0.5)

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_vfr_frame_timestamps_monotonic_at_boundary(self):
        """Output frame timestamps are strictly increasing across a cut."""
        out = self._out("pts")
        keeps = [(0.0, 2.0), (4.0, 6.0), (8.0, 10.0)]
        plan = _make_plan_from_keeps(keeps, source_duration=30.0)
        _render_plan(self.vfr_src, plan, out)

        # Inspect frames around the first concatenation boundary (~2.0s).
        pts = _frame_pts(out, 1.7, 16)
        self.assertGreaterEqual(len(pts), 4)
        for earlier, later in zip(pts, pts[1:]):
            self.assertGreater(
                later, earlier,
                f"frame timestamps must be strictly increasing, got {pts}",
            )

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_mixed_frame_rate_source_renders(self):
        """A source with differing frame rates renders to a valid video-only file."""
        out = self._out("mixed")
        plan = _make_plan_from_keeps([(0.0, 6.0)], source_duration=6.0)
        result = _render_plan(self.mixed_src, plan, out)

        self.assertTrue(out.exists())
        self.assertTrue(result.has_video)
        self.assertFalse(result.has_audio)
        self.assertAlmostEqual(result.duration_seconds, 6.0, delta=0.5)
        data = _probe_streams(out)
        self.assertEqual(_video_stream(data).get("codec_name"), "h264")
        self.assertIsNone(_audio_stream(data))

    @unittest.skipIf(not HAS_FFMPEG, "FFmpeg/FFprobe not available")
    def test_vfr_output_streams_are_valid(self):
        """Rendered VFR output has a decodable video and audio stream."""
        out = self._out("valid")
        keeps = [(0.0, 3.0), (6.0, 9.0)]
        plan = _make_plan_from_keeps(keeps, source_duration=30.0)
        result = _render_plan(self.vfr_src, plan, out)

        data = _probe_streams(out)
        v = _video_stream(data)
        a = _audio_stream(data)
        self.assertIsNotNone(v)
        self.assertIsNotNone(a)
        self.assertGreater(result.output_size_bytes, 0)
        # Both streams must be present and of the expected codecs.
        self.assertEqual(v.get("codec_name"), "h264")
        self.assertEqual(a.get("codec_name"), "aac")


class TestVFRFilterGraphUnit(unittest.TestCase):
    """Unit tests documenting the VFR tail-padding filtergraph policy."""

    def test_segment_tail_is_padded_to_planned_duration(self):
        from render import _build_filter_complex
        keeps = [EditSegment(2.0, 4.0, 2.0), EditSegment(8.0, 11.0, 3.0)]
        graph = _build_filter_complex(keeps, has_audio=True)
        # Each video segment is padded (tpad clone) and re-trimmed to its exact
        # planned duration so VFR tails do not shorten the segment.
        self.assertIn("tpad=stop_mode=clone:stop_duration=2.0", graph)
        self.assertIn("trim=0:2.0", graph)
        self.assertIn("tpad=stop_mode=clone:stop_duration=3.0", graph)
        self.assertIn("trim=0:3.0", graph)
        # Existing structure is preserved.
        self.assertIn("trim=start=2.0:end=4.0", graph)
        self.assertIn("concat=n=2:v=1:a=0[v]", graph)

    def test_video_only_graph_still_pads(self):
        from render import _build_filter_complex
        keeps = [EditSegment(0.0, 2.0, 2.0)]
        graph = _build_filter_complex(keeps, has_audio=False)
        self.assertIn("tpad=stop_mode=clone", graph)
        self.assertNotIn("atrim", graph)


# ---------------------------------------------------------------------------
# Phase 4.2 - Final render safety: keep-segment timestamp validation.
#
# Malformed keep segments (negative start, end beyond the source duration,
# end-before-start, non-finite) must be rejected up front with a clear error,
# before any FFmpeg work. Without this, FFmpeg's trim/tpad silently clamps the
# timestamps and produces a shorter real span plus a frozen tail that can still
# pass stream-duration validation. Rejection happens before the source is
# probed, so these tests use a dummy source file and need no FFmpeg.
# ---------------------------------------------------------------------------

class TestRenderSegmentValidation(unittest.TestCase):
    """Timestamp validation of keep segments (no FFmpeg required)."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.src_dir = self.temp_dir / "src"
        self.src_dir.mkdir(parents=True, exist_ok=True)
        # Dummy source: validation rejects before the source is ever probed.
        self.src = self.src_dir / "source.mp4"
        self.src.write_bytes(b"not a real video")
        self.out_dir = self.temp_dir / "out"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.out = self.out_dir / RENDERED_FILENAME

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _plan(self, keeps, source_duration=10.0):
        segs = [EditSegment(s, e, round(e - s, 6)) for s, e in keeps]
        kept = round(sum(e - s for s, e in keeps), 6)
        return EditPlan(
            job_id="job1",
            source_video=str(self.src),
            source_duration=source_duration,
            removals=[],
            keeps=segs,
            removed_duration=0.0,
            kept_duration=kept,
            removal_count=0,
            review_complete=True,
        )

    def _assert_rejected(self, plan, needle):
        with self.assertRaises(RenderError) as ctx:
            render_edit_plan(str(self.src), plan, str(self.out))
        self.assertIn(needle, str(ctx.exception))
        # No output and no temporary render file may be left behind.
        self.assertFalse(self.out.exists())
        leftovers = [
            f for f in os.listdir(self.out_dir)
            if f.startswith(".render_tmp_")
        ]
        self.assertEqual(leftovers, [])

    def test_negative_start_rejected(self):
        self._assert_rejected(
            self._plan([(-1.0, 3.0)]), "start must be non-negative"
        )

    def test_end_beyond_source_rejected(self):
        self._assert_rejected(
            self._plan([(9.0, 11.0)]), "exceeds the source duration"
        )

    def test_end_before_start_rejected(self):
        self._assert_rejected(
            self._plan([(5.0, 3.0)]), "end must be >= start"
        )

    def test_non_finite_timestamp_rejected(self):
        self._assert_rejected(
            self._plan([(float("nan"), 3.0)]), "non-finite timestamp"
        )

    def test_zero_duration_segment_is_allowed(self):
        # A zero-length segment is safe (concat ignores it) and must not be
        # rejected by the validator.
        from render import _validate_keep_segments
        _validate_keep_segments(
            [EditSegment(2.0, 2.0, 0.0), EditSegment(3.0, 5.0, 2.0)], 10.0
        )

    def test_in_bounds_segments_pass(self):
        from render import _validate_keep_segments
        _validate_keep_segments(
            [EditSegment(0.0, 4.0, 4.0), EditSegment(4.0, 10.0, 6.0)], 10.0
        )

    def test_end_exactly_at_source_duration_allowed(self):
        from render import _validate_keep_segments
        _validate_keep_segments([EditSegment(0.0, 10.0, 10.0)], 10.0)


if __name__ == "__main__":
    unittest.main()
