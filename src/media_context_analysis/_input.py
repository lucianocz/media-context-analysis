"""Local input identity and the input options shared by probe and decode."""

from __future__ import annotations

import os
import re
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from media_context_analysis.errors import (
    AnalysisLimitError,
    CorruptMediaError,
    InvalidMediaHandleError,
    MediaNotFoundError,
    UnsupportedMediaError,
)

MAX_INPUT_BYTES = 8 * 1024**3
MAX_ALLOCATION = 256 * 1024**2
MAX_PIXELS = 4096 * 2304
MAX_STREAMS = 64
DEMUXERS = "matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,avi,mpeg,mpegts,ogg,flac,mp3,wav"


@dataclass(frozen=True)
class MediaInput:
    path: Path
    identity: os.stat_result
    fd: int | None = None

    @property
    def pass_fds(self) -> tuple[int, ...]:
        return () if self.fd is None else (self.fd,)

    def check_unchanged(self) -> None:
        try:
            current = self.path.stat() if self.fd is None else os.fstat(self.fd)
        except OSError as exc:
            raise CorruptMediaError("media became inaccessible during analysis") from exc
        if not os.path.samestat(current, self.identity) or (
            current.st_size,
            current.st_mtime_ns,
        ) != (self.identity.st_size, self.identity.st_mtime_ns):
            raise CorruptMediaError("media changed during analysis")


def input_args(video: MediaInput | Path, *, mov: bool = False) -> list[str]:
    path = video.path if isinstance(video, MediaInput) else video.absolute()
    options = [
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        DEMUXERS,
        "-max_streams",
        str(MAX_STREAMS),
        "-max_pixels",
        str(MAX_PIXELS),
    ]
    if mov:
        options.extend(["-enable_drefs", "0", "-use_absolute_path", "0"])
    return [*options, "-i", f"file:{path}"]


def _validate_size(info: os.stat_result) -> None:
    if info.st_size <= 0:
        raise CorruptMediaError("media file is empty")
    if info.st_size > MAX_INPUT_BYTES:
        raise AnalysisLimitError("media exceeds the input byte limit")


@contextmanager
def open_path(path: Path) -> Iterator[MediaInput]:
    fd = None
    try:
        try:
            if sys.platform == "win32":
                path = Path(os.path.abspath(path))
                _check_windows_local(path)
                info = path.lstat()
            elif sys.platform == "linux":
                if not path.is_file():
                    raise MediaNotFoundError(f"media file not found: {path}")
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
                if fd < 3:
                    replacement = _duplicate(fd)
                    os.close(fd)
                    fd = replacement
                info = os.fstat(fd)
            else:
                info = path.stat()
        except OSError as exc:
            raise MediaNotFoundError(f"media file could not be opened: {path}") from exc
        if not stat.S_ISREG(info.st_mode):
            raise MediaNotFoundError(f"media file is not a regular file: {path}")
        _validate_size(info)
        source = path.absolute() if fd is None else Path(f"/proc/self/fd/{fd}")
        yield MediaInput(source, info, fd)
    finally:
        if fd is not None:
            os.close(fd)


def _check_windows_local(path: Path) -> None:
    if sys.platform != "win32":
        raise UnsupportedMediaError("Windows path validation requires Windows")
    import ctypes

    if not re.fullmatch(r"[a-zA-Z]:\\", path.anchor) or ":" in str(path)[2:]:
        raise UnsupportedMediaError("media requires a local Windows drive path")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetDriveTypeW.argtypes = [ctypes.c_wchar_p]
    kernel.GetDriveTypeW.restype = ctypes.c_uint
    if kernel.GetDriveTypeW(path.anchor) not in (2, 3, 5, 6):
        raise UnsupportedMediaError("media requires a local Windows drive")
    for component in (*reversed(path.parents), path):
        if component.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise UnsupportedMediaError("media path must not traverse Windows reparse points")


@contextmanager
def open_handle(fd: int) -> Iterator[MediaInput]:
    if sys.platform != "linux":
        raise InvalidMediaHandleError("descriptor input requires Linux")
    if isinstance(fd, bool) or not isinstance(fd, int) or fd < 0:
        raise InvalidMediaHandleError("media descriptor must be an open read-only file descriptor")
    import fcntl

    try:
        owned = _duplicate(fd)
    except (OSError, OverflowError) as exc:
        raise InvalidMediaHandleError("media descriptor is invalid or closed") from exc
    try:
        try:
            info = os.fstat(owned)
            flags = fcntl.fcntl(owned, fcntl.F_GETFL)
        except OSError as exc:
            raise InvalidMediaHandleError("media descriptor could not be inspected") from exc
        if not stat.S_ISREG(info.st_mode) or flags & (os.O_ACCMODE | os.O_PATH):
            raise InvalidMediaHandleError("media descriptor must be a readable regular file")
        _validate_size(info)
        yield MediaInput(Path(f"/proc/self/fd/{owned}"), info, owned)
    finally:
        os.close(owned)


def _duplicate(fd: int) -> int:
    if sys.platform == "linux":
        import fcntl

        return fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3)
    raise InvalidMediaHandleError("descriptor input requires Linux")
