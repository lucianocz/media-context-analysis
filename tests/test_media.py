"""Public analyze() against synthetic media and unusable files."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from media_context_analysis import analyze, analyze_fd
from media_context_analysis.errors import (
    AnalysisCancelledError,
    AnalysisLimitError,
    AnalysisTimeoutError,
    CorruptMediaError,
    FFmpegFailedError,
    FFmpegNotFoundError,
    InvalidMediaHandleError,
    InvalidOptionsError,
    MediaNotFoundError,
    UnsupportedMediaError,
)
from media_context_analysis.ffmpeg import extract_visual, media_streams, probe_file, resolve_tool
from media_context_analysis.options import AnalysisOptions
from media_context_analysis.params import DetectorParams

TOKEN = "SecretSubtitleTokenXYZ"


def _require_tools() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg and ffprobe are required")


@pytest.mark.skipif(sys.platform != "linux", reason="Linux inherited descriptor input")
@pytest.mark.parametrize("replace", [False, True])
def test_descriptor_keeps_seekable_original_bytes(
    tmp_path: Path,
    replace: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import media_context_analysis.ffmpeg as execution

    _require_tools()
    path = tmp_path / "variable.mp4"
    # Keep the MP4 index at EOF. Drop alternate frames during the second half
    # to exercise a variable timestamp cadence before the fixed 4 fps filter.
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=160x90:r=12:d=4",
        "-f",
        "lavfi",
        "-i",
        "sine=sample_rate=16000:duration=4",
        "-vf",
        r"select=lt(t\,2)+not(mod(n\,2))",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        str(path),
    )
    options = AnalysisOptions(include_diagnostics=True)
    expected = analyze(path, options)
    assert expected.diagnostics is not None
    assert expected.diagnostics.shot_stats["frame_count"] == 16
    spawn = execution._popen
    inputs: list[list[str]] = []

    def observe(command: list[str], pass_fds: tuple[int, ...]) -> subprocess.Popen[bytes]:
        if "-i" in command:
            assert len(pass_fds) == 1
            assert command[command.index("-i") + 1] == f"file:/proc/self/fd/{pass_fds[0]}"
            for flag, value in (
                ("-protocol_whitelist", "file"),
                ("-max_alloc", str(256 * 1024**2)),
                ("-enable_drefs", "0"),
                ("-use_absolute_path", "0"),
            ):
                assert command[command.index(flag) + 1] == value
            assert str(path) not in command
            inputs.append(command)
        else:
            assert not pass_fds
        return spawn(command, pass_fds)

    monkeypatch.setattr(execution, "_popen", observe)
    with path.open("rb") as original:
        original.seek(10)
        path.unlink()
        if replace:
            path.write_bytes(b"not the authorized media")
        observed = analyze_fd(original.fileno(), options)
        assert observed.to_dict() == expected.to_dict()
        assert original.tell() == 10
    assert path.exists() is replace
    assert len(inputs) == 3


def test_descriptor_rejects_invalid_input(tmp_path: Path) -> None:
    with pytest.raises(InvalidMediaHandleError):
        analyze_fd(-1)
    if sys.platform != "linux":
        return
    reading, writing = os.pipe()
    try:
        with pytest.raises(InvalidMediaHandleError):
            analyze_fd(reading)
    finally:
        os.close(reading)
        os.close(writing)
    with pytest.raises(InvalidMediaHandleError):
        analyze_fd(reading)
    path = tmp_path / "write-only"
    with path.open("wb") as stream, pytest.raises(InvalidMediaHandleError):
        analyze_fd(stream.fileno())
    with path.open("rb") as stream, pytest.raises(CorruptMediaError, match="empty"):
        analyze_fd(stream.fileno())
    fd = os.open(path, os.O_PATH)
    try:
        with pytest.raises(InvalidMediaHandleError):
            analyze_fd(fd)
    finally:
        os.close(fd)


def test_observed_input_mutation_fails_analysis(
    tmp_path: Path,
    clip: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("media_context_analysis.analyze")
    path = tmp_path / "changing.mkv"
    shutil.copyfile(clip, path)
    probe_file = module.probe_file

    def probe_then_modify(*args: object, **kwargs: object) -> object:
        metadata = probe_file(*args, **kwargs)
        with path.open("ab") as writer:
            writer.write(b"content changed")
        return metadata

    monkeypatch.setattr(module, "probe_file", probe_then_modify)
    with pytest.raises(CorruptMediaError, match="changed during analysis"):
        analyze(path)


def test_explicit_audio_stream_is_decoded_by_absolute_index(tmp_path: Path) -> None:
    _require_tools()
    path = tmp_path / "multi.mkv"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=sample_rate=16000:duration=0.1",
        "-f",
        "lavfi",
        "-i",
        "color=s=160x90:d=4:r=12",
        "-f",
        "lavfi",
        "-i",
        "sine=sample_rate=16000:duration=4",
        "-map",
        "0:a",
        "-map",
        "1:v",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-c:a",
        "pcm_s16le",
        str(path),
    )
    default = analyze(path, AnalysisOptions(include_diagnostics=True))
    selected = analyze(path, AnalysisOptions(audio_stream_index=2, include_diagnostics=True))
    assert default.provenance.video_stream_index == selected.provenance.video_stream_index == 1
    assert default.provenance.audio_stream_index == 0
    assert selected.provenance.audio_stream_index == 2
    assert default.diagnostics is not None and default.diagnostics.audio_band is None
    assert selected.diagnostics is not None and selected.diagnostics.audio_band is not None
    for bad_index in (1, 3):
        with pytest.raises(UnsupportedMediaError, match="audio stream"):
            analyze(path, AnalysisOptions(audio_stream_index=bad_index))


def test_local_input_rejects_playlists_and_nested_demuxers(tmp_path: Path, clip: Path) -> None:
    fixtures = {
        "concat.mkv": f"ffconcat version 1.0\nfile '{clip.as_posix()}'\n",
        "playlist.mkv": (
            "#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:4,\n"
            "http://127.0.0.1:9/track.ts\n#EXT-X-ENDLIST\n"
        ),
    }
    for name, contents in fixtures.items():
        path = tmp_path / name
        path.write_text(contents, encoding="utf-8")
        with pytest.raises(CorruptMediaError):
            analyze(path)
    with pytest.raises((MediaNotFoundError, UnsupportedMediaError)):
        analyze("https://127.0.0.1:9/track.mp4")
    if sys.platform == "win32":
        with pytest.raises(UnsupportedMediaError, match="Windows drive"):
            analyze(r"\\127.0.0.1\share\track.mp4")


def test_real_decode_limits_are_errors(tmp_path: Path, clip: Path) -> None:
    with pytest.raises(AnalysisLimitError, match="sampled video frame"):
        analyze(clip, AnalysisOptions(max_media_seconds=1))
    path = tmp_path / "long_audio.mkv"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=s=160x90:d=0.5:r=12",
        "-f",
        "lavfi",
        "-i",
        "sine=sample_rate=16000:duration=2",
        "-c:v",
        "libx264",
        "-c:a",
        "pcm_s16le",
        str(path),
    )
    with pytest.raises(AnalysisLimitError, match="decoded audio sample"):
        analyze(path, AnalysisOptions(max_media_seconds=1))
    truncated = tmp_path / "truncated.mkv"
    payload = clip.read_bytes()
    truncated.write_bytes(payload[: len(payload) // 2])
    with pytest.raises((CorruptMediaError, FFmpegFailedError)):
        analyze(truncated)


@pytest.mark.parametrize(
    ("sample", "message"),
    [(float("nan"), "non-finite audio samples"), (1e30, "feature calculation range")],
)
def test_invalid_float_audio_fails_analysis(tmp_path: Path, sample: float, message: str) -> None:
    _require_tools()
    pcm = tmp_path / "input.f32"
    pcm.write_bytes(np.full(16_000, sample, dtype="<f4").tobytes())
    path = tmp_path / "invalid-float.mkv"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=s=160x90:d=1:r=12",
        "-f",
        "f32le",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-i",
        str(pcm),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-c:a",
        "copy",
        str(path),
    )
    with pytest.raises(CorruptMediaError, match=message):
        analyze(path)


def test_input_size_and_cancellation_during_real_decode(
    clip: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import media_context_analysis._input as local_input
    import media_context_analysis.ffmpeg as execution

    with monkeypatch.context() as limit:
        limit.setattr(local_input, "MAX_INPUT_BYTES", clip.stat().st_size - 1)
        with pytest.raises(AnalysisLimitError, match="input byte"):
            analyze(clip)
    cancel = threading.Event()
    histogram = execution.hsv_histogram

    def stop_after_frame(*args: object) -> object:
        cancel.set()
        return histogram(*args)

    previous_children = set(execution._active)
    monkeypatch.setattr(execution, "hsv_histogram", stop_after_frame)
    with pytest.raises(AnalysisCancelledError):
        analyze(clip, AnalysisOptions(cancel_event=cancel))
    assert execution._active == previous_children


def _ffmpeg(*args: str) -> None:
    completed = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", "replace")[-2000:]
        raise AssertionError(detail)


def _video(path: Path, *, audio: bool, cut: bool = False) -> None:
    duration = "4" if cut else "2"
    command = ["-f", "lavfi", "-i", "color=c=red:s=160x90:d=2:r=12"]
    if cut:
        command.extend(["-f", "lavfi", "-i", "color=c=blue:s=160x90:d=2:r=12"])
    if audio:
        command.extend(
            ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=16000:duration={duration}"]
        )
    if cut:
        command.extend(["-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]"])
        if audio:
            command.extend(["-map", "2:a", "-shortest"])
    elif audio:
        command.append("-shortest")
    else:
        command.append("-an")
    command.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if audio:
        command.extend(["-c:a", "aac", "-b:a", "64k"])
    command.append(str(path))
    _ffmpeg(*command)


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    _require_tools()
    path = tmp_path_factory.mktemp("media") / "clip.mkv"
    _video(path, audio=True, cut=True)
    return path


def test_invalid_options_are_rejected() -> None:
    with pytest.raises(InvalidOptionsError):
        AnalysisOptions(timeout_s=0).validate()
    with pytest.raises(InvalidOptionsError):
        AnalysisOptions(timeout_s=float("nan")).validate()
    with pytest.raises(InvalidOptionsError):
        AnalysisOptions(timeout_s=float("inf")).validate()
    with pytest.raises(InvalidOptionsError):
        AnalysisOptions(timeout_s=float("-inf")).validate()
    with pytest.raises(InvalidOptionsError):
        AnalysisOptions(timeout_s=True).validate()  # type: ignore[arg-type]
    with pytest.raises(InvalidOptionsError):
        AnalysisOptions(video_threads=0).validate()
    with pytest.raises(InvalidOptionsError):
        AnalysisOptions(video_threads=True).validate()  # type: ignore[arg-type]
    AnalysisOptions(timeout_s=None, video_threads=16).validate()
    with pytest.raises(InvalidOptionsError, match="audio_stream_index"):
        AnalysisOptions(audio_stream_index=-1).validate()
    with pytest.raises(InvalidOptionsError, match="max_media_seconds"):
        AnalysisOptions(max_media_seconds=7201).validate()


def test_missing_empty_and_directory(tmp_path: Path) -> None:
    with pytest.raises(MediaNotFoundError):
        analyze(tmp_path / "missing.mkv")
    with pytest.raises(MediaNotFoundError):
        analyze(tmp_path)
    empty = tmp_path / "empty.mkv"
    empty.write_bytes(b"")
    with pytest.raises(CorruptMediaError):
        analyze(empty)


def test_corrupt_audio_only_and_silent(tmp_path: Path) -> None:
    _require_tools()
    corrupt = tmp_path / "corrupt.mkv"
    corrupt.write_bytes(b"\x1a\x45\xdf\xa3not-a-real-container")
    with pytest.raises(CorruptMediaError):
        analyze(corrupt)
    audio_only = tmp_path / "tone.m4a"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=16000:duration=1",
        "-c:a",
        "aac",
        str(audio_only),
    )
    with pytest.raises(UnsupportedMediaError):
        analyze(audio_only)
    silent = tmp_path / "silent.mkv"
    _video(silent, audio=False)
    result = analyze(silent, AnalysisOptions(timeout_s=60))
    assert result.provenance.subtitles_used is False
    assert result.timeline is not None
    assert all(event.scores.audio_vote == "unavailable" for event in result.timeline)


def test_analyze_is_deterministic_and_ignores_subtitle_text(clip: Path, tmp_path: Path) -> None:
    options = AnalysisOptions(include_diagnostics=True, video_threads=1, timeout_s=60)
    first = analyze(clip, options)
    second = analyze(clip, options)
    assert first.timeline
    assert first.to_json() == second.to_json()
    assert first.diagnostics is not None
    assert first.provenance.video_threads == 1
    assert first.provenance.audio_threads == 1
    assert first.provenance.detector_params["ffmpeg_threads"] == 2
    assert ".jpg" not in first.to_json()
    assert ".png" not in first.to_json()
    plain = analyze(clip, AnalysisOptions(timeout_s=60))
    assert plain.diagnostics is None

    cues = tmp_path / "cues.srt"
    cues.write_text(f"1\n00:00:00,000 --> 00:00:01,000\n{TOKEN}\n", encoding="utf-8")
    muxed = tmp_path / "with subs.mkv"
    _ffmpeg("-i", str(clip), "-i", str(cues), "-map", "0", "-map", "1", "-c", "copy", str(muxed))
    subtitled = analyze(muxed, AnalysisOptions(timeout_s=60))
    assert TOKEN not in subtitled.to_json()
    assert "with subs.mkv" not in subtitled.to_json()
    assert plain.timeline == subtitled.timeline
    assert "media" not in subtitled.to_dict()


def test_unicode_path_timeout_cancel_and_tool_override(clip: Path, tmp_path: Path) -> None:
    folder = tmp_path / "vidĂ© o"
    folder.mkdir()
    target = folder / "clĂ­p.mkv"
    shutil.copyfile(clip, target)
    found = shutil.which("ffmpeg")
    probe = shutil.which("ffprobe")
    assert found and probe
    result = analyze(target, AnalysisOptions(ffmpeg=found, ffprobe=probe, timeout_s=60))
    assert "clĂ­p.mkv" not in result.to_json()
    assert result.provenance.ffmpeg_version
    with pytest.raises(FFmpegNotFoundError):
        analyze(target, AnalysisOptions(ffmpeg="media-context-analysis-missing-tool"))
    import threading

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(AnalysisCancelledError):
        analyze(target, AnalysisOptions(cancel_event=cancel))
    with pytest.raises(AnalysisTimeoutError):
        analyze(target, AnalysisOptions(timeout_s=0.01))


def test_relative_filename_starting_with_dash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _require_tools()
    _video(tmp_path / "-dash.mp4", audio=False)
    monkeypatch.chdir(tmp_path)
    result = analyze(Path("-dash.mp4"), AnalysisOptions(timeout_s=60))
    assert result.timeline is not None


def test_short_audio_stays_unavailable_and_visual_analysis_continues(tmp_path: Path) -> None:
    _require_tools()
    path = tmp_path / "short-audio.mkv"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=160x90:d=2:r=12",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=16000:duration=0.2",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        str(path),
    )
    result = analyze(path, AnalysisOptions(timeout_s=60, include_diagnostics=True))
    assert result.timeline is not None
    assert all(event.scores.audio_vote == "unavailable" for event in result.timeline)
    assert result.diagnostics is not None
    assert result.diagnostics.audio_band is None


def test_attached_picture_is_not_selected_as_video() -> None:
    picture = {
        "codec_type": "video",
        "codec_name": "mjpeg",
        "index": 0,
        "disposition": {"attached_pic": 1},
    }
    real = {
        "codec_type": "video",
        "codec_name": "h264",
        "width": 160,
        "height": 90,
        "index": 1,
        "disposition": {"attached_pic": 0},
    }
    audio = {"codec_type": "audio", "codec_name": "aac", "index": 2}
    video, selected_audio, subtitles = media_streams({"streams": [picture, real, audio]})
    assert video["index"] == 1
    assert selected_audio is not None and selected_audio["codec_name"] == "aac"
    assert subtitles == 0
    for flag in (1, True, "1"):
        only = {
            "streams": [{"codec_type": "video", "index": 0, "disposition": {"attached_pic": flag}}]
        }
        with pytest.raises(UnsupportedMediaError):
            media_streams(only)


def test_attached_cover_is_not_the_analyzed_picture(tmp_path: Path) -> None:
    _require_tools()
    cover = tmp_path / "cover.jpg"
    picture = tmp_path / "picture.mkv"
    combined = tmp_path / "combined.mp4"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=32x32:d=1:r=1",
        "-frames:v",
        "1",
        str(cover),
    )
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=160x90:d=2:r=12",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(picture),
    )
    _ffmpeg(
        "-i",
        str(picture),
        "-i",
        str(cover),
        "-map",
        "0:v",
        "-map",
        "1:v",
        "-c",
        "copy",
        "-disposition:v:1",
        "attached_pic",
        str(combined),
    )
    probed = probe_file(
        combined,
        resolve_tool(None, "ffprobe"),
        deadline=None,
        cancel_event=None,
    )
    streams = probed["streams"]
    assert isinstance(streams, list)
    assert any(
        isinstance(stream, dict) and (stream.get("disposition") or {}).get("attached_pic") == 1
        for stream in streams
    )
    selected, _audio, _subtitles = media_streams(probed)
    assert selected["codec_name"] == "h264"
    result = analyze(combined, AnalysisOptions(timeout_s=60))
    assert result.provenance.video_stream_index == selected["index"]
    cover_index = next(
        stream["index"]
        for stream in streams
        if isinstance(stream, dict) and (stream.get("disposition") or {}).get("attached_pic") == 1
    )
    with pytest.raises(UnsupportedMediaError, match="not a usable video"):
        analyze(combined, AnalysisOptions(video_stream_index=cover_index))


def test_visual_decode_uses_the_probed_stream_index(tmp_path: Path) -> None:
    _require_tools()
    path = tmp_path / "two.mkv"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=160x90:d=1:r=12",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=160x90:d=1:r=12",
        "-map",
        "0:v",
        "-map",
        "1:v",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    )
    ffmpeg = resolve_tool(None, "ffmpeg")
    params = DetectorParams()
    red = extract_visual(
        path,
        ffmpeg,
        params,
        {"index": 0},
        video_threads=1,
        deadline=None,
        cancel_event=None,
    )
    blue = extract_visual(
        path,
        ffmpeg,
        params,
        {"index": 1},
        video_threads=1,
        deadline=None,
        cancel_event=None,
    )
    assert red["hists"].shape[0] > 0
    assert blue["hists"].shape[0] > 0
    assert not np.allclose(red["hists"][0], blue["hists"][0])


@pytest.mark.parametrize("index", [-1, True, 1.5, "1"])
def test_invalid_video_stream_options(index: object) -> None:
    with pytest.raises(InvalidOptionsError, match="video_stream_index"):
        AnalysisOptions(video_stream_index=index).validate()  # type: ignore[arg-type]


def test_video_selection_ignores_invalid_streams_and_orders_by_area_then_index() -> None:
    def video(index: int, width: int, height: int) -> dict[str, object]:
        return {"codec_type": "video", "index": index, "width": width, "height": height}

    candidates = [
        video(9, 320, 180),
        video(3, 320, 180),
        video(0, 160, 90),
        video(1, 0, 500),
        video(2, 900, -1),
        video(-1, 900, 900),
        {"codec_type": "video", "index": 10, "width": True, "height": 900},
        {"codec_type": "video", "index": 11, "height": 900},
        {"codec_type": "video", "width": 900, "height": 900},
    ]
    probed: dict[str, object] = {"streams": candidates}
    assert media_streams(probed)[0]["index"] == 3
    assert media_streams(probed, video_stream_index=0)[0]["index"] == 0
    for index in (1, 2, 10, 11, 99):
        with pytest.raises(UnsupportedMediaError, match=f"index {index}"):
            media_streams(probed, video_stream_index=index)
    with pytest.raises(CorruptMediaError, match="no stream list"):
        media_streams({"streams": "invalid"})


@pytest.fixture(scope="module")
def multi_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    _require_tools()
    path = tmp_path_factory.mktemp("multi-video") / "multiple.mkv"
    # FFmpeg's default-disposition stream is small and constant; the larger
    # streams have a visible cut, so public events prove the decode mapping.
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=green:s=160x90:d=4:r=12",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=320x180:d=2:r=12",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=320x180:d=2:r=12",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=320x180:d=4:r=12",
        "-filter_complex",
        "[1:v][2:v]concat=n=2:v=1:a=0[cut]",
        "-map",
        "0:v",
        "-map",
        "[cut]",
        "-map",
        "3:v",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-disposition:v:0",
        "default",
        "-disposition:v:1",
        "0",
        "-disposition:v:2",
        "0",
        str(path),
    )
    return path


def test_default_and_explicit_selection_decode_the_effective_video(multi_video: Path) -> None:
    default = analyze(multi_video, AnalysisOptions(timeout_s=60, include_diagnostics=True))
    explicit = analyze(
        multi_video,
        AnalysisOptions(timeout_s=60, include_diagnostics=True, video_stream_index=1),
    )
    assert default.provenance.video_stream_index == 1
    assert default.to_json() == explicit.to_json()
    assert len(default.timeline) == 1
    assert default.timeline[0].time_s == 2.0
    for index in (0, 2):
        selected = analyze(multi_video, AnalysisOptions(timeout_s=60, video_stream_index=index))
        assert selected.provenance.video_stream_index == index
        assert selected.timeline == ()
    with pytest.raises(UnsupportedMediaError, match="index 99"):
        analyze(multi_video, AnalysisOptions(video_stream_index=99))


@pytest.mark.parametrize("stop", ["cancel", "timeout"])
def test_no_success_if_stopped_during_result_assembly(
    clip: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    module = importlib.import_module("media_context_analysis.analyze")
    assemble = module._assemble
    cancel = threading.Event()
    clock = time.monotonic()

    def stopped_assembly(*args: object, **kwargs: object) -> object:
        result = assemble(*args, **kwargs)
        if stop == "cancel":
            cancel.set()
        else:
            monkeypatch.setattr(module.time, "monotonic", lambda: clock + 120)
        return result

    monkeypatch.setattr(module, "_assemble", stopped_assembly)
    error = AnalysisCancelledError if stop == "cancel" else AnalysisTimeoutError
    with pytest.raises(error):
        analyze(clip, AnalysisOptions(timeout_s=60, cancel_event=cancel))
