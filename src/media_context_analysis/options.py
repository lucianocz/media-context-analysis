"""Caller settings that do not change the frozen detection thresholds."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

from media_context_analysis.errors import InvalidOptionsError

DEFAULT_TIMEOUT_S = 1800.0
MAX_MEDIA_SECONDS = 7200


@dataclass(kw_only=True)
class AnalysisOptions:
    """Options for :func:`media_context_analysis.analyze`.

    ``video_threads`` limits FFmpeg video decode. Audio decode stays on one
    thread. Detection thresholds are not configurable: they stay at the
    validated defaults. ``video_stream_index`` selects an FFprobe stream index;
    ``None`` selects the largest valid video, breaking ties by the lowest index.
    """

    ffmpeg: str | None = None
    ffprobe: str | None = None
    timeout_s: float | None = DEFAULT_TIMEOUT_S
    video_threads: int = 2
    video_stream_index: int | None = None
    include_diagnostics: bool = False
    cancel_event: threading.Event | None = None
    audio_stream_index: int | None = None
    max_media_seconds: int = MAX_MEDIA_SECONDS

    def validate(self) -> None:
        if self.timeout_s is not None and (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not math.isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise InvalidOptionsError("timeout_s must be a finite number of seconds greater than 0")
        if (
            isinstance(self.video_threads, bool)
            or not isinstance(self.video_threads, int)
            or not 1 <= self.video_threads <= 16
        ):
            raise InvalidOptionsError("video_threads must be an integer from 1 to 16")
        for name, value in (
            ("video_stream_index", self.video_stream_index),
            ("audio_stream_index", self.audio_stream_index),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise InvalidOptionsError(f"{name} must be a nonnegative integer or None")
        if (
            isinstance(self.max_media_seconds, bool)
            or not isinstance(self.max_media_seconds, int)
            or not 1 <= self.max_media_seconds <= MAX_MEDIA_SECONDS
        ):
            raise InvalidOptionsError(
                f"max_media_seconds must be an integer from 1 to {MAX_MEDIA_SECONDS}"
            )
