"""Decode audio and transcribe clips on their logical timeline."""

import gc
import io
import math
from dataclasses import dataclass

from .media import probe_media
ASR_MODEL = "distil-whisper/distil-large-v3.5-ct2"
ASR_REVISION = "9793ccc07920e0f830e1dba0343efcdf0ef8c903"


@dataclass(frozen=True)
class TextRecord:
    t0: float
    t1: float
    text: str


def normalize_segment(start, end, text, duration):
    if (
        not all(math.isfinite(value) for value in (start, end, duration))
        or not 0 <= start <= end
        or duration <= 0
    ):
        raise ValueError("Invalid ASR time interval")
    text = " ".join(text.strip().split())
    if not text or end == start or start >= duration:
        return None
    return TextRecord(start, min(end, duration), text)


def decode_audio(path, *, sampling_rate):
    """Mono decoder adapted from faster-whisper 1.2.1 (MIT)."""
    import av
    import numpy as np
    from faster_whisper.audio import _group_frames, _ignore_invalid_frames, _resample_frames

    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sampling_rate)
    raw, dtype = io.BytesIO(), None
    # PyAV 19 rejects the upstream metadata_errors argument.
    with av.open(str(path), mode="r") as container:
        frames = _ignore_invalid_frames(container.decode(audio=0))
        frames = _resample_frames(_group_frames(frames, 500000), resampler)
        for frame in frames:
            array = frame.to_ndarray()
            dtype = array.dtype
            raw.write(array)
    del resampler
    gc.collect()
    return np.frombuffer(raw.getbuffer(), dtype=dtype).astype(np.float32) / 32768.0



class WhisperAsr:
    def __init__(self):
        self.model = None

    def transcribe(self, clip):
        if probe_media(clip.path)["audio_streams"] == 0:
            return None
        if self.model is None:
            from faster_whisper import WhisperModel
            from huggingface_hub import snapshot_download

            local_model = snapshot_download(ASR_MODEL, revision=ASR_REVISION, token=False)
            self.model = WhisperModel(
                local_model, device="cuda", compute_type="float16", local_files_only=True
            )
        audio = decode_audio(clip.path, sampling_rate=self.model.feature_extractor.sampling_rate)
        segments, _ = self.model.transcribe(
            audio, vad_filter=True, condition_on_previous_text=True, word_timestamps=False
        )
        rows = []
        for segment in segments:
            row = normalize_segment(segment.start, segment.end, segment.text, clip.t1 - clip.t0)
            if row is not None:
                rows.append(TextRecord(clip.t0 + row.t0, clip.t0 + row.t1, row.text))
        return rows
