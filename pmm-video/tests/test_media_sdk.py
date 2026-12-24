"""PyAV integration. All media in this file is generated locally."""

import io
import shutil
import subprocess
import wave

import pytest
from pmm_video import media


def make_clip(path, video, *extra):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg needed for synthetic media")
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            video,
            *extra,
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.mark.parametrize("rate", ["4", "30000/1001"])
def test_seek_and_half_open_intervals(tmp_path, rate):
    p = make_clip(tmp_path / "sample.mp4", f"testsrc2=s=64x48:r={rate}:d=5")
    first = list(media.sample(p, 0, 2.5, fps=2))
    second = list(media.sample(p, 2.5, 5, fps=2))
    assert len(first) == len(second) == 5
    assert first[-1][0] < 2.5 <= second[0][0]
    assert all(
        t <= stamp < t + 0.04
        for t, (stamp, _) in zip([n / 2 for n in range(10)], first + second)
    )


def test_index_samples_only_the_frame_still_on_screen(tmp_path):
    path = make_clip(tmp_path / "slow.mp4", "testsrc2=s=64x48:r=2:d=1")
    first, second = media.sample(path, 0, 1, fps=2)
    assert not list(media.sample(path, 0.25, 0.5))
    assert list(media.sample(path, 0.25, 0.5, active_if_empty=True)) == [
        (0.25, first[1])
    ]
    assert list(media.sample(path, 0.25, 0.75, active_if_empty=True)) == [second]
    assert not list(media.sample(path, 1.0, 1.1, active_if_empty=True))


def test_audio_alignment_and_boundaries(tmp_path):
    p = make_clip(
        tmp_path / "speech.mov",
        "color=s=64x48:r=1:d=130",
        "-itsoffset",
        "0.125",
        "-f",
        "lavfi",
        "-i",
        "sine=sample_rate=16000:duration=130",
        "-c:a",
        "pcm_s16le",
    )
    chunks = list(media.audio_windows(p, 120))
    assert len(chunks) == 2
    joined = []
    for wav, size in zip(chunks, (120, 10)):
        with wave.open(io.BytesIO(wav)) as stream:
            assert stream.getparams()[:4] == (1, 2, 16000, size * 16000)
            joined.append(stream.readframes(size * 16000))
    assert joined[0][:4000] == bytes(4000)
    assert any(joined[0][4000:4050])
    assert any(joined[1][:100])
    with pytest.raises(ValueError):
        list(media.audio_windows(p, 121))


@pytest.mark.parametrize("ext", [".srt", ".vtt"])
def test_empty_clearing_cues_do_not_discard_other_text(tmp_path, ext):
    video = tmp_path / "movie.mp4"
    sidecar = video.with_suffix(ext)
    header = "WEBVTT\n\n" if ext == ".vtt" else ""
    clear = "2\n00:00:01.000 --> 00:00:02.000\n"
    sidecar.write_text(header + "1\n00:00:00.000 --> 00:00:01.000\nHello\n\n" + clear)
    assert media.subtitles(video, 2) == (ext[1:], [{"t0": 0, "t1": 1, "text": "Hello"}])
    sidecar.write_text(header + clear)
    with pytest.raises(ValueError, match="No applicable"):
        media.subtitles(video, 2)
    sidecar.write_text(header + clear.replace("02.000", "00.500"))
    with pytest.raises(ValueError, match="interval"):
        media.subtitles(video, 2)


def test_missing_and_corrupt(tmp_path):
    p = tmp_path / "bad.mp4"
    with pytest.raises((ValueError, FileNotFoundError)):
        media.probe(p)
    p.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        media.probe(p)


@pytest.mark.parametrize("srt", ["", "1\n00:00:10,000 --> 00:00:11,000\nOut of range"])
def test_sidecar_with_no_applicable_cues_tries_next_format(tmp_path, srt):
    path = tmp_path / "lesson.mp4"
    path.with_suffix(".srt").write_text(srt, encoding="utf-8")
    with pytest.raises(ValueError):
        media.subtitles(path, 4.0)
    path.with_suffix(".vtt").write_text(
        "WEBVTT\n\n00:01.000 --> 00:02.000\nA valid cue.", encoding="utf-8"
    )
    assert media.subtitles(path, 4.0) == (
        "vtt",
        [{"t0": 1, "t1": 2, "text": "A valid cue."}],
    )


def test_broken_subtitle_link_does_not_enable_transcription(tmp_path):
    path = tmp_path / "lesson.mp4"
    try:
        path.with_suffix(".srt").symlink_to(tmp_path / "unavailable.srt")
    except OSError:
        pytest.skip("Cannot create symlinks")
    with pytest.raises(ValueError):
        media.subtitles(path, 4)


@pytest.mark.parametrize(
    ("extension", "cue"),
    [
        (".srt", "1\n00:00:09,000 --> 00:00:12,000\nSpoken after the cut."),
        (".vtt", "WEBVTT\n\n00:09.000 --> 00:12.000\nSpoken after the cut."),
    ],
)
def test_subtitle_crossing_file_end_reports_invalid_sidecar(tmp_path, extension, cue):
    path = tmp_path / "split.mp4"
    path.with_suffix(extension).write_text(cue)
    with pytest.raises(ValueError, match="Subtitle cue.*recording"):
        media.subtitles(path, 10)


@pytest.mark.parametrize("identifier", ["NOTEworthy", "STYLE-1", "REGION-2"])
def test_webvtt_keeps_cue_ids_that_share_a_header_prefix(tmp_path, identifier):
    path = tmp_path / "clip.mp4"
    path.with_suffix(".vtt").write_text(
        "WEBVTT\n\nNOTE metadata\nIgnored comment.\n\n"
        f"{identifier}\n00:00.500 --> 00:01.000\nRead this.\n",
        encoding="utf-8",
    )
    assert media.subtitles(path, 2) == (
        "vtt",
        [{"t0": 0.5, "t1": 1.0, "text": "Read this."}],
    )


@pytest.mark.parametrize("offset", [0, 2, 12])
def test_matroska_audio_does_not_extend_the_recording(tmp_path, offset):
    path = make_clip(
        tmp_path / "uneven.mkv",
        "testsrc2=s=64x48:r=2:d=3",
        "-f",
        "lavfi",
        "-i",
        "sine=sample_rate=16000:duration=25",
        "-vf",
        f"setpts=PTS+{offset}/TB",
        "-fps_mode",
        "passthrough",
        "-c:a",
        "pcm_s16le",
    )
    assert media.probe(path) == (3, True)
    assert [stamp for stamp, _ in media.sample(path, 0, 3)] == [0, 1, 2]
    (chunk,) = media.audio_windows(path, 10)
    with wave.open(io.BytesIO(chunk)) as stream:
        assert stream.getnframes() == 48000
        assert any(stream.readframes(100))
