"""Small, deterministic screen recordings. Uses only the SDK's PyAV and Pillow."""

from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

_BLUE = "#92c8ff"
_GREEN = "#76f2bd"
_RED = "#ff826f"
_AMBER = "#ffcf78"


def _screen(name, second):
    if name.startswith("part-"):
        elapsed = (int(name[-1]) - 1) * 20 + second
        label = f"RELEASE  /  08     +00:{elapsed:02d}"
        if elapsed < 20:
            return label, "Build", "COMPLETE", "Artifact ready", _GREEN
        if elapsed < 40:
            return label, "Test", "PASSED", "42 checks passed", _GREEN
        if elapsed < 46:
            return label, "Deploy", "RUNNING", "Verifying release", _BLUE
        return label, "Deploy", "E314", "FAILED    Health check", _RED
    if name in ("north", "south"):
        total = 76 if name == "north" else 91
        done = second >= 12
        count = total if done else 5 * second
        return (
            "INVENTORY  /  " + name.upper(),
            "Cartons counted",
            str(count),
            "FINAL" if done else "SCANNING",
            _GREEN if done else _BLUE,
        )
    return "DISPATCH  /  GATE 04", "Shipment", "PENDING", "Awaiting pickup", _AMBER


def _frame(name, second):
    panel, label, value, detail, color = _screen(name, second)
    image = Image.new("RGB", (768, 432), "#0b1324")
    draw = ImageDraw.Draw(image)

    def text(x, y, message, size, fill):
        draw.text((x, y), message, fill, font=ImageFont.load_default(size=size), anchor="lt")

    text(42, 34, panel, 24, "#c4d1e9")
    text(626, 34, f"00:{second:02d}", 26, "#ffffff")
    draw.rounded_rectangle((36, 89, 732, 373), radius=22, fill="#182742")
    text(71, 123, label, 32, "#d9e5fc")
    text(66, 186, value, 80, "#ffffff")
    draw.rounded_rectangle((70, 295, 698, 353), radius=10, fill=color)
    text(89, 311, detail, 27, "#0b1324")
    draw.line((40, 400, 728, 400), fill="#344563", width=5)
    draw.line((40, 400, 40 + 688 * (second + 1) // 20, 400), fill=color, width=5)
    return image


def record(directory: Path, name: str):
    """Write a 20-second clip at one frame per second."""
    path = directory / f"{name}.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=1)
        codec = stream.codec_context
        codec.width, codec.height = 768, 432
        codec.pix_fmt = "yuv420p"
        codec.bit_rate = 800_000
        for second in range(20):
            frame = av.VideoFrame.from_image(_frame(name, second))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path
