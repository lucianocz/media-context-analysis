# Public API

Import the library as `media_context_analysis`. The distribution name is `media-context-analysis`.

## Analysis entry points

```python
def analyze(path: str | Path, options: AnalysisOptions | None = None) -> AnalysisResult: ...
def analyze_fd(fd: int, options: AnalysisOptions | None = None) -> AnalysisResult: ...
```

`analyze` takes a stable local path. On Windows, supply a regular file on a local drive without reparse points in the path. On Linux the library opens the path once and pins the resulting file.

`analyze_fd` takes an already validated, read-only descriptor for a regular file on Linux. The caller owns the descriptor, keeps it open during the call, and holds authority over the source and its content for the duration of analysis. The library passes its own duplicate to each media subprocess, using seekable access through the child's `/proc/self/fd`. Renaming, unlinking, or replacing the original path leaves the open input usable. The caller's offset is preserved. Procfs and permission to read the pinned file through procfs are required. The file's contents must stay stable. An open descriptor pins identity, and the library rejects observed size or modification-time changes.

The deadline and the cancel event are checked during each subprocess, while processing decoded output, and between stages. An expired deadline or a set cancel event fails the analysis. Cancellation during a detector computation is observed when it returns. A service that requires immediate termination of the Python worker should supervise the worker and its descendants externally.

On Linux each child starts a new session and launches FFmpeg or FFprobe with a 2 GiB address-space limit, capped by any stricter inherited limit. Cleanup kills its process group. Normal interpreter shutdown also kills active owned children. A Linux guardian must track descendant ownership across sessions to cover worker death and processes that leave their group. Escaped writers can keep pipe readers alive until the writers exit.

On Windows 10 or newer, each child is assigned atomically at creation to a library-owned Job Object with kill-on-close and a 2 GiB job commit limit. Closing the job or terminating the host kills its descendants. Incompatible parent jobs or unsupported CPython process interfaces raise `FFmpegFailedError`. The launcher supports CPython 3.11 through 3.14.

Video selection excludes cover art and streams without positive dimensions or a valid index. The default chooses the largest pixel area, breaking ties by lowest index. Audio selection defaults to the first audio stream when present. Explicit selection requires an eligible stream of the requested type at that absolute FFprobe index. The effective indices appear in provenance.

A selected audio stream that fails to decode fails analysis. A nonempty track shorter than one analysis window leaves acoustic votes `unavailable` and still records its index. Files without audio are analyzed from the picture alone.

### Input and decode limits

- FFmpeg and FFprobe read only via the `file` protocol. Allowed demuxers are Matroska/WebM, MOV/MP4 family, AVI, MPEG program and transport streams, Ogg, FLAC, MP3, and WAV. MOV external track references and absolute reference paths are disabled. The decoder sends raw samples through stdout.
- Input is limited to 8 GiB, with up to 64 streams and 9,437,184 pixels per decoded video frame. FFmpeg and FFprobe cap individual allocations at 256 MiB in addition to the subprocess memory limit.
- The default decode budget is 28,800 sampled frames and 115,200,000 resampled audio samples. `max_media_seconds` lowers both budgets. The limit applies to decoded samples and video timestamps. Exceeding it raises `AnalysisLimitError` without returning a partial timeline.
- Probe and version output are capped at 8 MiB per pipe. Decode diagnostics are capped at 32 MiB. Visual frames and PCM are read with bounded queues and reduced to detector features. The frame and audio budgets bound the retained feature count.

## AnalysisOptions

Fields are keyword-only.

| Field | Default | Meaning |
| --- | --- | --- |
| `ffmpeg` | `None` | Executable name or path. `None` uses `PATH`. |
| `ffprobe` | `None` | Executable name or path. `None` uses `PATH`. |
| `timeout_s` | `1800` | Whole-analysis limit in seconds. Use a finite positive value. `None` and values over 1800 use the 1800-second ceiling. |
| `video_stream_index` | `None` | FFprobe stream index to analyze; `None` uses the deterministic default. |
| `audio_stream_index` | `None` | FFprobe audio stream index to analyze. `None` uses the first audio stream, if present. |
| `max_media_seconds` | `7200` | Integer from 1 to 7200 that sets the video timestamp and decoded sample budgets. |
| `video_threads` | `2` | FFmpeg video decode threads, from 1 to 16. |
| `include_diagnostics` | `False` | Include raw candidates and detector statistics. |
| `cancel_event` | `None` | `threading.Event`. When set, analysis raises `AnalysisCancelledError`. |

`validate()` raises `InvalidOptionsError`. Booleans are rejected for numeric options. A stream index must be a non-negative integer or `None`. Detection thresholds stay at the validated defaults.

`detector_params.ffmpeg_threads` in the result stays `2`. `provenance.video_threads` is the thread count actually used.

## AnalysisResult

`to_dict()`, `to_json()`, `from_dict()`, and `from_json()` convert the document. `to_json()` uses UTF-8, two-space indent, LF line endings, and a trailing newline. Non-finite numbers are rejected. Nested dictionaries are copied at the serialization boundary. Key order is part of the contract and is documented in [schema.md](schema.md).

`schema_version` must be `MAJOR.MINOR.PATCH`, using ASCII integers without leading zeroes. A different major, or any other shape, raises `ValueError`. Extra keys are ignored. A true `forces_translation_segment`, `creates_translation_segment`, `subtitles_used`, or `audio_deletes_events` raises `ValueError`.

The supported public surface is `media_context_analysis.__all__`, this command-line interface, and the JSON schema. Other modules are importable and are not a compatibility promise.

## Errors

All analysis failures subclass `MediaContextAnalysisError`.

| Exception | When |
| --- | --- |
| `InvalidOptionsError` | Options are unusable. |
| `MediaNotFoundError` | The path is missing or is not a file. |
| `InvalidMediaHandleError` | The descriptor is invalid, closed, unreadable, nonregular, or used outside Linux. |
| `AnalysisLimitError` | The input, decoded samples, or captured tool output exceeds a resource limit. |
| `UnsupportedMediaError` | The file has no eligible video stream, or the selected index is unavailable. |
| `CorruptMediaError` | The file is empty, or the probe or decode is inconsistent. |
| `FFmpegNotFoundError` | FFmpeg or FFprobe cannot be started from the configured path. |
| `FFmpegFailedError` | FFmpeg or FFprobe exits with an error. |
| `AnalysisTimeoutError` | The deadline is exceeded. The subprocess is killed. |
| `AnalysisCancelledError` | The cancel event is set. The subprocess is killed. |

## Command line

`media-context-analysis` and `python -m media_context_analysis` call the same entry point.

| Argument | Meaning |
| --- | --- |
| `path` | Local video file. |
| `-o`, `--output` | Write JSON to this file instead of stdout. |
| `--diagnostics` | Include diagnostics. |
| `--timeout` | Timeout in seconds. |
| `--ffmpeg`, `--ffprobe` | Tool path or name. |
| `--threads` | Video decode threads. |
| `--verbose` | Print a traceback on failure. |
| `--version` | Print the package version. |

The process does not create a missing output directory. That directory is checked before analysis starts. JSON written to a file uses LF line endings on every platform. Stdout is UTF-8.
