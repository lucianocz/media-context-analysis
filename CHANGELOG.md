# Changelog

## 0.3.0

- Add `analyze_fd` for Linux callers with a validated, read-only descriptor. FFprobe and both decoders use the pinned file after its path is renamed, unlinked, or replaced.
- Add explicit audio stream selection by absolute FFprobe index. Schema `2.1.0` adds the effective audio stream index to provenance and reads schema `2.0.0` documents.
- Restrict analysis to self-contained local media in supported containers. Apply input, decode, diagnostic, time, and subprocess memory limits. `timeout_s=None` now uses the 1800-second ceiling.
- Fail analysis when a stream ends with a partial frame or the reader exits without reporting EOF.
- Retain the detector thresholds, event categories, and representative timestamp rules.

## 0.2.0 - 2026-11-12

- Breaking: JSON schema `2.0.0` removes `media` and the `MediaMetadata` model. Results contain only schema version, provenance, timeline, groups, and diagnostics.
- Select the largest eligible video stream by pixel area, with lowest-index tie breaking. `AnalysisOptions.video_stream_index` selects an explicit FFprobe index; provenance records the effective index.
- Contain Windows subprocesses in kill-on-close Job Objects from creation; reject incompatible parent-job restrictions. Preserve Linux process-group cleanup.
- Bound subprocess cleanup for cancellation, timeout, and failures, including queued output.
- Preserve detector thresholds, scoring, event timestamps, categories, priorities, and grouping.

## 0.1.0 - 2026-11-12

Initial release.

- `analyze` API and `media-context-analysis` command
- JSON schema `1.0.0`, with media metadata and detector provenance
- Visual event timeline and representative seek times
- An audio vote on each visual event. Audio does not add or delete events
- `brief_insert_return` groups that do not remove events
- Timeouts and cancellation during decode
- Portable JSON: file name only, LF line endings, and schema `MAJOR.MINOR.PATCH`
