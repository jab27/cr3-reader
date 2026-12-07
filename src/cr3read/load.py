"""Unpack the visible Bayer mosaic from a Canon CR3 file."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rawpy


@dataclass(frozen=True)
class ColorPlane:
    """One color from the Bayer mosaic, in its own half-resolution array."""

    name: str
    pixels: np.ndarray


@dataclass(frozen=True)
class RawFrame:
    """Visible sensor pixels and the camera values needed to interpret them.

    ``black_level`` and ``white_balance`` follow ``channel_order``, which is
    LibRaw's channel order (often ``RGBG``), not the spatial ``pattern``.
    ``rgb_xyz_matrix`` is rawpy's camera matrix with shape (4, 3).
    """

    bayer: np.ndarray
    pattern: str
    channel_order: str
    black_level: tuple[int, int, int, int]
    white_level: int
    white_balance: tuple[float, float, float, float]
    rgb_xyz_matrix: np.ndarray = field(
        default_factory=lambda: np.zeros((4, 3), dtype=np.float64)
    )


def color_planes(frame: RawFrame) -> tuple[ColorPlane, ColorPlane, ColorPlane, ColorPlane]:
    """Split the mosaic into its four colors, row by row.

    For ``RGGB`` the order is red, green on the red rows, green on the blue
    rows, then blue. Each array is a view of ``frame.bayer``.
    """
    if len(frame.pattern) != 4:
        raise ValueError(f"expected a 2x2 pattern, got {frame.pattern!r}")
    cuts = (
        (slice(0, None, 2), slice(0, None, 2)),
        (slice(0, None, 2), slice(1, None, 2)),
        (slice(1, None, 2), slice(0, None, 2)),
        (slice(1, None, 2), slice(1, None, 2)),
    )
    return tuple(
        ColorPlane(letter, frame.bayer[rows, cols])
        for letter, (rows, cols) in zip(frame.pattern, cuts, strict=True)
    )


def bayer_pattern(channel_order: str, raw_pattern: np.ndarray) -> str:
    """Return the 2×2 mosaic, row by row, such as ``RGGB``."""
    letters = []
    for row in range(2):
        for col in range(2):
            letters.append(channel_order[int(raw_pattern[row, col])])
    return "".join(letters)


def open_raw(path: str | Path, shot: int = 0) -> rawpy.RawPy:
    """Open a CR3 file with LibRaw.

    ``shot`` must be chosen before the file is opened. ``rawpy.imread`` sets
    it afterwards, and by then LibRaw has already picked the main RAW track.
    """
    raw = rawpy.RawPy()
    raw.set_unpack_params(shot_select=shot)
    raw.open_file(str(path))
    return raw


def load_cr3(path: str | Path, shot: int = 0) -> RawFrame:
    """Open a CR3 file and copy its visible Bayer pixels.

    ``shot`` 0 is the main RAW image. ``shot`` 1 is CRX_DUAL, the extra
    full-size RAW in a dual pixel file (container track 5). LibRaw raises
    if that image is not in the file. The copy is independent of LibRaw,
    so it stays valid after this returns.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    with open_raw(file_path, shot) as raw:
        bayer = np.array(raw.raw_image_visible, copy=True)
        channel_order = raw.color_desc.decode("ascii")
        pattern = bayer_pattern(channel_order, np.asarray(raw.raw_pattern))
        black_level = _four_ints(raw.black_level_per_channel, "black level")
        white_level = int(raw.white_level)
        white_balance = _four_floats(raw.camera_whitebalance, "white balance")
        rgb_xyz_matrix = np.array(raw.rgb_xyz_matrix, dtype=np.float64, copy=True)

    if bayer.dtype != np.uint16:
        bayer = bayer.astype(np.uint16, copy=False)
    return RawFrame(
        bayer=bayer,
        pattern=pattern,
        channel_order=channel_order,
        black_level=black_level,
        white_level=white_level,
        white_balance=white_balance,
        rgb_xyz_matrix=rgb_xyz_matrix,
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
