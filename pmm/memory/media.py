"""Metadata probes through the PyAV dependency used by faster-whisper."""

import math


def probe_media(path):
    import av

    with av.open(str(path)) as container:
        duration = container.duration / av.time_base if container.duration is not None else None
        if duration is None:
            durations = [
                float(stream.duration * stream.time_base)
                for stream in container.streams.video
                if stream.duration is not None
            ]
            duration = max(durations, default=None)
        if duration is None or not math.isfinite(duration) or duration <= 0:
            raise ValueError("Copied video duration must be finite and positive")
        return {"duration_s": duration, "audio_streams": len(container.streams.audio)}
