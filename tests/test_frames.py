import io
from pathlib import Path

from PIL import Image

from pmm.frames import FrameStore, VideoMeta, frame_indices


def test_single_clip_linspace_uses_raw_frame_indices():
    assert frame_indices(VideoMeta(4.0, 500), 0, 70) == [
        index * 280 // 63 for index in range(64)
    ]


def test_non_integer_fps_uses_integer_stride():
    assert frame_indices(VideoMeta(2.75, 20), 1, 3) == [2, 4, 6, 8]


def test_equal_times_and_one_frame_span_return_empty():
    assert frame_indices(VideoMeta(4.0, 12), 1.25, 1.25) == []
    assert frame_indices(VideoMeta(4.0, 12), 0, 0.24) == []


class Source:
    def __init__(self):
        self.opens = []
        self.decoded = []

    def open(self, path):
        self.opens.append(path)
        color = {"first": 12, "second": 23}[path.name]
        source = self

        class Reader:
            meta = VideoMeta(1.0, 90)

            def decode(self, indices):
                source.decoded.append((path.name, indices))
                return [Image.new("RGB", (4, 4), (color, index, 0)) for index in indices]

            def close(self):
                pass

        return Reader()


def pixel(png):
    with Image.open(io.BytesIO(png)) as image:
        return image.getpixel((0, 0))


def test_multiple_clips_use_stable_sort_then_global_linspace():
    source = Source()
    clips = [(Path("first"), 0, 89), (Path("second"), 0, 89)]
    batch = FrameStore(source=source).frames(clips, 0, 89)
    indices = [index * 179 // 63 for index in range(64)]
    assert batch.timestamps == [index // 2 for index in indices]
    assert [pixel(png) for png in batch.pngs] == [
        ((12, 23)[index % 2], index // 2, 0) for index in indices
    ]
    assert sum(len(values) for _, values in source.decoded) == 64


def test_png_cache_avoids_decode_and_recovers_corruption(tmp_path):
    source = Source()
    first = tmp_path / "first"
    first.touch()
    store = FrameStore(cache=tmp_path / "cache", source=source)
    clips = [(first, 0, 89)]
    expected = store.frames(clips, 0, 5)
    assert store.frames(clips, 0, 5) == expected
    assert source.opens == [first]
    next(store.cache.rglob("0.png")).write_bytes(b"invalid")
    assert store.frames(clips, 0, 5) == expected
    assert source.decoded[-1][1] == [0]
