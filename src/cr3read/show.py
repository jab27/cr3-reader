"""Show the Bayer color planes and the other pictures stored in a CR3 file."""

from __future__ import annotations

import base64
import io
import struct
import tkinter as tk
import zlib

import numpy as np
from PIL import Image

from cr3read.container import ContentItem
from cr3read.load import RawFrame, color_planes

_DISPLAY_EDGE = 480
_TINT = {"R": 0, "G": 1, "B": 2}


def show_planes(frame: RawFrame, title: str, images: tuple[ContentItem, ...] = ()) -> None:
    """Open a window with the four color planes and any embedded JPEG pictures."""
    root = tk.Tk()
    root.title(title)
    photos: list[tk.PhotoImage] = []
    used: set[int] = set()
    for index, plane in enumerate(color_planes(frame)):
        black = _black_level(frame, plane.name, used)
        photo = _tinted_photo(plane.pixels, black, frame.white_level, plane.name)
        photos.append(photo)
        cell = tk.Frame(root)
        cell.grid(row=index // 2, column=index % 2, padx=8, pady=8)
        tk.Label(cell, image=photo).pack()
        tk.Label(cell, text=f"{plane.name}  {plane.pixels.shape[0]} x {plane.pixels.shape[1]}").pack()

    pictures = [item for item in images if item.image is not None]
    if pictures:
        tk.Label(root, text="Andre billeder i filen").grid(
            row=2, column=0, columnspan=2, sticky="w", padx=8, pady=(12, 0)
        )
        for index, item in enumerate(pictures):
            photo = _jpeg_photo(item.image)
            photos.append(photo)
            cell = tk.Frame(root)
            cell.grid(row=3, column=index, padx=8, pady=8)
            tk.Label(cell, image=photo).pack()
            tk.Label(cell, text=f"{item.name}  {item.width} x {item.height}").pack()
    root.mainloop()


def _black_level(frame: RawFrame, letter: str, used: set[int]) -> int:
    for index, channel in enumerate(frame.channel_order):
        if channel == letter and index not in used:
            used.add(index)
            return frame.black_level[index]
    raise ValueError(f"{letter!r} is not in channel order {frame.channel_order!r}")


def _tinted_photo(pixels: np.ndarray, black: int, white: int, letter: str) -> tk.PhotoImage:
    step = max(1, max(pixels.shape) // _DISPLAY_EDGE)
    sample = pixels[::step, ::step]
    span = max(white - black, 1)
    gray = np.clip((sample.astype(np.float32) - black) / span, 0, 1)
    level = (gray * 255).astype(np.uint8)
    rgb = np.zeros((*level.shape, 3), dtype=np.uint8)
    rgb[..., _TINT[letter]] = level
    payload = base64.b64encode(_png(np.ascontiguousarray(rgb))).decode("ascii")
    return tk.PhotoImage(data=payload)


def _jpeg_photo(blob: bytes) -> tk.PhotoImage:
    image = Image.open(io.BytesIO(blob)).convert("RGB")
    image.thumbnail((_DISPLAY_EDGE, _DISPLAY_EDGE))
    rgb = np.asarray(image, dtype=np.uint8)
    payload = base64.b64encode(_png(np.ascontiguousarray(rgb))).decode("ascii")
    return tk.PhotoImage(data=payload)


def _png(rgb: np.ndarray) -> bytes:
    height, width, _ = rgb.shape
    rows = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        check = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", check)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
