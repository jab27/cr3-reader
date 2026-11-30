"""Unpack the visible Bayer mosaic from a Canon CR3 file."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rawpy


@dataclass(frozen=True)
class RawFrame:
    """Visible sensor pixels and the camera values needed to interpret them.

    ``black_level`` and ``white_balance`` follow ``channel_order``, which is
    LibRaw's channel order (often ``RGBG``), not the spatial ``pattern``.
    """

    bayer: np.ndarray
    pattern: str
    channel_order: str
    black_level: tuple[int, int, int, int]
    white_level: int
    white_balance: tuple[float, float, float, float]


def bayer_pattern(channel_order: str, raw_pattern: np.ndarray) -> str:
    """Return the 2×2 mosaic, row by row, such as ``RGGB``."""
    letters = []
    for row in range(2):
        for col in range(2):
            letters.append(channel_order[int(raw_pattern[row, col])])
    return "".join(letters)


def load_cr3(path: str | Path) -> RawFrame:
    """Open a CR3 file and copy its visible Bayer pixels.

    The copy is independent of LibRaw, so it stays valid after this returns.
    Files LibRaw cannot decode raise LibRaw's own error.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    with rawpy.imread(str(file_path)) as raw:
        bayer = np.array(raw.raw_image_visible, copy=True)
        channel_order = raw.color_desc.decode("ascii")
        pattern = bayer_pattern(channel_order, np.asarray(raw.raw_pattern))
        black_level = _four_ints(raw.black_level_per_channel, "black level")
        white_level = int(raw.white_level)
        white_balance = _four_floats(raw.camera_whitebalance, "white balance")

    if bayer.dtype != np.uint16:
        bayer = bayer.astype(np.uint16, copy=False)
    return RawFrame(
        bayer=bayer,
        pattern=pattern,
        channel_order=channel_order,
        black_level=black_level,
        white_level=white_level,
        white_balance=white_balance,
    )


def _four_ints(values: Iterable[float], name: str) -> tuple[int, int, int, int]:
    numbers = tuple(int(value) for value in values)
    if len(numbers) != 4:
        raise ValueError(f"expected 4 {name} values, got {numbers}")
    return numbers[0], numbers[1], numbers[2], numbers[3]


def _four_floats(values: Iterable[float], name: str) -> tuple[float, float, float, float]:
    numbers = tuple(float(value) for value in values)
    if len(numbers) != 4:
        raise ValueError(f"expected 4 {name} values, got {numbers}")
    return numbers[0], numbers[1], numbers[2], numbers[3]
