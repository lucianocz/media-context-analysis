# media-context-analysis

`media-context-analysis` reads a local video file and returns a versioned JSON timeline of visual events. Each event has a time, a category, evidence, uncertainty, and seek timestamps. The library does not extract, store, or return images.

It does not read subtitles, translate text, call a metadata service, or open a translation segment. A suggested context break is advisory.

## Features

- Compact visual timeline: `brief_visual_insert`, `visual_departure`, `sharp_stable_cut`, and `palette_shift`
- Seek times for the sample before the cut, the middle of the previous shot, and the sample after the cut
- An audio vote on each visual event. Audio does not add or delete events
- Optional `brief_insert_return` groups that do not remove events
- Timeouts and cancellation while frames are still being decoded
- Linux input from a validated, open file descriptor
- JSON schema `2.1.0`, with effective video and audio stream indices

## Requirements

- Python 3.11, 3.12, 3.13, or 3.14
- Windows 10 or newer, or Linux
- FFmpeg and FFprobe on `PATH`, or paths passed in by the caller

FFmpeg is not bundled. Video decode uses two threads by default. Audio decode uses one thread. NumPy is the only required Python dependency.

## Installation

```bash
pip install "git+https://github.com/lucianocz/media-context-analysis.git"
```

This package is not published to PyPI. From a clone, `pip install -e ".[dev]"` installs the test tools.

## Python API

```python
from media_context_analysis import AnalysisOptions, analyze

result = analyze("episode.mkv", AnalysisOptions(include_diagnostics=False))
for event in result.timeline:
    print(event.time, event.category, event.priority)
print(result.to_json())
```

`analyze(path, options=None)` returns an `AnalysisResult`. By default, analysis uses the largest eligible video stream and the first audio stream. Use `AnalysisOptions(video_stream_index=2, audio_stream_index=3)` to select absolute FFprobe stream indices. Event times lie on a 4 fps grid, so a cut can be up to 0.25 s earlier than `time_s`.

On Linux, use `analyze_fd(validated_file.fileno(), options)` when the caller already holds a validated, read-only media file. Keep the file open during the call. On Windows, pass a stable local path, such as a snapshot prepared by the caller. Analysis accepts self-contained media in supported local containers and raises an error if it exceeds a resource limit.

## Command line

```bash
media-context-analysis episode.mkv -o events.json --diagnostics
python -m media_context_analysis episode.mkv --threads 2 --timeout 1800
```

Exit codes are `0` for success, `2` for usage or invalid options, `3` for unusable media or exceeded resource limits, `4` for FFmpeg or FFprobe failure, `5` for timeout, `6` for cancellation, and `1` for other errors. JSON is written to stdout or to `--output`. The parent directory of `--output` must already exist.

## Documentation

- [Public API](docs/api.md)
- [JSON schema 2.1.0](docs/schema.md)
- [Security](SECURITY.md)
- [Changelog](CHANGELOG.md)

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
