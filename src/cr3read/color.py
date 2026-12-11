"""Camera color, histograms, and the numbers shown under the picture."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cr3read.load import RawFrame, color_planes

SPACES = ("sRGB", "Adobe RGB", "ProPhoto RGB")
_BINS = 256
_TINT = {"R": 0, "G": 1, "B": 2}

# Linear RGB to XYZ. sRGB and Adobe RGB share D65. ProPhoto uses D50.
_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_ADOBE_TO_XYZ = np.array(
    [
        [0.5767309, 0.1855540, 0.1881852],
        [0.2973769, 0.6273491, 0.0752741],
        [0.0270343, 0.0706872, 0.9911085],
    ],
    dtype=np.float64,
)
_PROPHOTO_TO_XYZ = np.array(
    [
        [0.7976749, 0.1351917, 0.0313534],
        [0.2880402, 0.7118741, 0.0000857],
        [0.0000000, 0.0000000, 0.8252100],
    ],
    dtype=np.float64,
)
_BRADFORD = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ],
    dtype=np.float64,
)
D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
D50 = np.array([0.96422, 1.0, 0.82521], dtype=np.float64)
_EQUAL = np.ones(3, dtype=np.float64)
_D65_FROM_EQUAL = None  # filled below
_D50_FROM_D65 = None


def _adaptation(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    """Bradford matrix that carries ``source`` white to ``destination`` white."""
    source_lms = _BRADFORD @ source
    destination_lms = _BRADFORD @ destination
    scale = np.diag(destination_lms / source_lms)
    return np.linalg.inv(_BRADFORD) @ scale @ _BRADFORD


_D65_FROM_EQUAL = _adaptation(_EQUAL, D65)
_D50_FROM_D65 = _adaptation(D65, D50)
_XYZ_TO_SPACE = {
    "sRGB": np.linalg.inv(_SRGB_TO_XYZ),
    "Adobe RGB": np.linalg.inv(_ADOBE_TO_XYZ),
    "ProPhoto RGB": np.linalg.inv(_PROPHOTO_TO_XYZ),
}


def camera_to_xyz_matrix(rgb_xyz_matrix: np.ndarray) -> np.ndarray:
    """3×3 matrix from white-balanced camera RGB to D65 XYZ.

    rawpy's matrix is LibRaw's ``cam_xyz``. On these CR3 files it maps XYZ to
    camera RGB (positive diagonal, negative crosstalk). Each row is scaled to
    sum to 1, the inverse sends camera white to equal-energy XYZ, and Bradford
    moves that white to D65.
    """
    stored = np.asarray(rgb_xyz_matrix, dtype=np.float64)[:3, :]
    totals = stored.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1
    camera_to_equal = np.linalg.inv(stored / totals)
    return _D65_FROM_EQUAL @ camera_to_equal


DEMOSAIC = (
    "2×2",
    "Nearest neighbor",
    "LINEAR",
    "AHD",
    "DCB",
    "PPG",
    "VNG",
    "DHT",
    "AAHD",
)


def nearest_linear(frame: RawFrame) -> np.ndarray:
    """Full-size camera RGB. Missing colors are copied from the nearest sample.

    Black level, white level, and white balance match ``camera_linear``.
    """
    height, width = frame.bayer.shape
    channels = [np.full((height, width), np.nan, dtype=np.float32) for _ in range(3)]
    used: set[int] = set()
    green_index = frame.channel_order.index("G")
    green_wb = frame.white_balance[green_index] or 1.0
    for row, col, letter in zip((0, 0, 1, 1), (0, 1, 0, 1), frame.pattern, strict=True):
        black, balance = _plane_levels(frame, letter, used)
        span = max(frame.white_level - black, 1)
        sample = frame.bayer[row::2, col::2].astype(np.float32)
        channels[_TINT[letter]][row::2, col::2] = (sample - black) / span * (balance / green_wb)
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    for index, plane in enumerate(channels):
        rgb[..., index] = _nearest_fill(plane)
    return rgb


def demosaic_linear(path: Path, method: str, shot: int = 0) -> np.ndarray:
    """Full-size camera RGB from rawpy, linear and still in camera color.

    ``shot`` matches :func:`cr3read.load.load_cr3`: 0 is the main image and
    1 is the dual pixel image.
    """
    import rawpy

    from cr3read.load import open_raw

    algorithm = getattr(rawpy.DemosaicAlgorithm, method)
    with open_raw(path, shot) as raw:
        rgb = raw.postprocess(
            demosaic_algorithm=algorithm,
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
            output_color=rawpy.ColorSpace.raw,
            use_camera_wb=True,
            user_flip=0,
        )
    return np.asarray(rgb, dtype=np.float32) / np.float32(65535)


def _nearest_fill(plane: np.ndarray) -> np.ndarray:
    """Copy each known sample to the closest empty pixels."""
    out = plane.copy()
    shifts = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
    for dy, dx in shifts:
        shifted = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
        if dy > 0:
            shifted[:dy, :] = np.nan
        elif dy < 0:
            shifted[dy:, :] = np.nan
        if dx > 0:
            shifted[:, :dx] = np.nan
        elif dx < 0:
            shifted[:, dx:] = np.nan
        missing = np.isnan(out)
        np.copyto(out, shifted, where=missing & ~np.isnan(shifted))
    return np.nan_to_num(out, nan=0.0)


def camera_linear(frame: RawFrame) -> np.ndarray:
    """Half-resolution camera RGB, black subtracted, scaled, then white balanced.

    The two green planes are averaged. Values may rise above 1 after white
    balance. The result is not demosaiced beyond the 2×2 grouping.
    """
    planes = color_planes(frame)
    height = min(plane.pixels.shape[0] for plane in planes)
    width = min(plane.pixels.shape[1] for plane in planes)
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    used: set[int] = set()
    green_index = frame.channel_order.index("G")
    green_wb = frame.white_balance[green_index] or 1.0
    green_sum = np.zeros((height, width), dtype=np.float32)
    green_count = 0
    for plane in planes:
        black, balance = _plane_levels(frame, plane.name, used)
        span = max(frame.white_level - black, 1)
        sample = plane.pixels[:height, :width].astype(np.float32)
        value = (sample - black) / span * (balance / green_wb)
        if plane.name == "G":
            green_sum += value
            green_count += 1
        else:
            rgb[..., _TINT[plane.name]] = value
    if green_count:
        rgb[..., 1] = green_sum / green_count
    return rgb


def linear_colorspace(
    camera_rgb: np.ndarray, cam_to_xyz: np.ndarray, space: str
) -> np.ndarray:
    """Camera RGB as linear values in ``space``. Channels may fall outside 0–1."""
    if space not in _XYZ_TO_SPACE:
        raise ValueError(f"unknown color space {space!r}")
    source = np.asarray(camera_rgb)
    dtype = np.float64 if source.ndim == 1 or source.dtype == np.float64 else np.float32
    xyz = source.astype(dtype, copy=False) @ np.asarray(cam_to_xyz, dtype=dtype).T
    if space == "ProPhoto RGB":
        xyz = xyz @ _D50_FROM_D65.astype(dtype).T
    return xyz @ _XYZ_TO_SPACE[space].astype(dtype).T


# A hair inside the boundary is rounding, not a color the palette cannot store.
_CLIP_EPS = 1e-4


def clip_mask(linear: np.ndarray) -> np.ndarray:
    """True where any channel is below 0 or above 1."""
    values = np.asarray(linear)
    return np.any((values < -_CLIP_EPS) | (values > 1 + _CLIP_EPS), axis=-1)


def encode_display(linear: np.ndarray, space: str) -> np.ndarray:
    """Gamma-encode a linear color image into 8-bit RGB, clipping into 0–1 first."""
    return np.clip(display_codes(linear, space), 0, 255).astype(np.uint8)


def display_codes(linear: np.ndarray, space: str) -> np.ndarray:
    """Color-space channel as an integer from 0 to 255 after that space's gamma.

    Values below 0 become 0 and values above 1 become 255.
    """
    gamma = 1.8 if space == "ProPhoto RGB" else 2.2
    shown = np.clip(np.asarray(linear, dtype=np.float32), 0, 1)
    shown = np.power(shown, 1.0 / gamma)
    return np.rint(shown * 255).astype(np.int32)


def paint_clip(display: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Paint clipped pixels red and leave the rest of the picture as it is."""
    return apply_clip(display, mask)


def apply_clip(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return a copy with clipped pixels painted red. ``image`` itself is unchanged."""
    painted = np.array(image, copy=True)
    painted[mask] = (255, 0, 0)
    return painted


def sensor_fraction(value: float, black: float, white: float) -> float:
    """Where ``value`` sits between black and white, clamped to the ends."""
    span = white - black
    if span <= 0:
        return 0.0
    return float(min(1.0, max(0.0, (value - black) / span)))


def plane_black(frame: RawFrame, tile: int) -> int:
    """Black level of one Bayer quadrant, in collage order."""
    used: set[int] = set()
    blacks = []
    for letter in frame.pattern:
        black, _balance = _plane_levels(frame, letter, used)
        blacks.append(black)
    return blacks[tile]


def raw_collage(frame: RawFrame, gamma: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Four tinted planes in a 2×2 grid, the sensor sample, and clip marks.

    Clip marks use the same grid. ``1`` and ``2`` are low and high black clip,
    ``3`` and ``4`` are low and high white clip. Strength is high only when
    every plane at that position is clipped.
    """
    planes = color_planes(frame)
    height = min(plane.pixels.shape[0] for plane in planes)
    width = min(plane.pixels.shape[1] for plane in planes)
    rgb = np.zeros((height * 2, width * 2, 3), dtype=np.uint8)
    sensor = np.zeros((height * 2, width * 2), dtype=np.uint16)
    kinds = np.zeros((4, height, width), dtype=np.uint8)
    used: set[int] = set()
    for index, plane in enumerate(planes):
        black, _balance = _plane_levels(frame, plane.name, used)
        sample = plane.pixels[:height, :width]
        origin_y = (index // 2) * height
        origin_x = (index % 2) * width
        sensor[origin_y : origin_y + height, origin_x : origin_x + width] = sample
        span = max(frame.white_level - black, 1)
        gray = np.clip((sample.astype(np.float32) - black) / span, 0, 1)
        if gamma:
            gray = np.power(gray, 1.0 / 2.2)
        rgb[origin_y : origin_y + height, origin_x : origin_x + width, _TINT[plane.name]] = (
            gray * 255
        ).astype(np.uint8)
        kind = np.zeros(sample.shape, dtype=np.uint8)
        kind[sample <= black] = 1
        kind[sample >= frame.white_level] = 2
        kinds[index] = kind
    high = np.all(kinds > 0, axis=0)
    marks = np.zeros((height * 2, width * 2), dtype=np.uint8)
    for index in range(4):
        origin_y = (index // 2) * height
        origin_x = (index % 2) * width
        tile = np.zeros((height, width), dtype=np.uint8)
        black = kinds[index] == 1
        white = kinds[index] == 2
        tile[black & ~high] = 1
        tile[black & high] = 2
        tile[white & ~high] = 3
        tile[white & high] = 4
        marks[origin_y : origin_y + height, origin_x : origin_x + width] = tile
    return rgb, sensor, marks


def raw_histograms(
    frame: RawFrame, rect: tuple[float, float, float, float] | None = None
) -> tuple[tuple[str, np.ndarray], ...]:
    """Five histograms of sensor samples: all pixels, then each Bayer plane.

    ``rect`` uses coordinates on the 2×2 collage, in the order left, top,
    right, bottom.
    """
    planes = color_planes(frame)
    height = min(plane.pixels.shape[0] for plane in planes)
    width = min(plane.pixels.shape[1] for plane in planes)
    used: set[int] = set()
    series: list[tuple[str, np.ndarray]] = []
    parts: list[np.ndarray] = []
    low = min(frame.black_level)
    for index, plane in enumerate(planes):
        black, _balance = _plane_levels(frame, plane.name, used)
        origin_x = (index % 2) * width
        origin_y = (index // 2) * height
        values = _crop(plane.pixels[:height, :width], rect, origin_x, origin_y)
        parts.append(np.ravel(values))
        series.append(
            (_plane_title(frame.pattern, index, plane.name), _counts(values, black, frame.white_level))
        )
    combined = np.concatenate(parts) if parts else np.array([], dtype=np.uint16)
    return (("All", _counts(combined, low, frame.white_level)), *series)


def camera_histograms(codes: np.ndarray) -> tuple[tuple[str, np.ndarray], ...]:
    """Four histograms of 0–255 color-space codes: all pixels, red, green, and blue.

    ``codes`` is height × width × 3. A channel that was outside 0–1 is already
    stored as 0 or 255, so it lands in an end bin.
    """
    values = np.asarray(codes)
    if values.size == 0:
        empty = _counts(np.array([]), 0, 256)
        return tuple((name, empty) for name in ("All", "Red", "Green", "Blue"))
    channels = [values[..., index].ravel() for index in range(values.shape[-1])]
    everything = np.concatenate(channels)
    named = ("All", "Red", "Green", "Blue")
    return tuple((name, _counts(channel, 0, 256)) for name, channel in zip(named, (everything, *channels), strict=True))


def mean_values(image: np.ndarray, rect: tuple[float, float, float, float]) -> np.ndarray:
    """Mean color of the pixels the rectangle covers. Empty rectangles yield zeros."""
    height, width = image.shape[:2]
    bounds = pixel_bounds(rect, height, width)
    if bounds is None:
        channels = image.shape[2] if image.ndim == 3 else 1
        return np.zeros(channels, dtype=np.float64)
    x0, y0, x1, y1 = bounds
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        channels = image.shape[2] if image.ndim == 3 else 1
        return np.zeros(channels, dtype=np.float64)
    if crop.ndim == 2:
        return np.array([float(crop.mean())])
    return crop.reshape(-1, crop.shape[-1]).mean(axis=0)


def pixel_bounds(
    rect: tuple[float, float, float, float], height: int, width: int
) -> tuple[int, int, int, int] | None:
    """Inclusive-exclusive pixel box touched by ``rect``, or None when it misses."""
    left, top, right, bottom = rect
    x0 = max(0, int(np.floor(min(left, right))))
    y0 = max(0, int(np.floor(min(top, bottom))))
    x1 = min(width, int(np.ceil(max(left, right))))
    y1 = min(height, int(np.ceil(max(top, bottom))))
    if x0 >= x1 or y0 >= y1:
        return None
    return x0, y0, x1, y1


def format_position(position: tuple[int, int] | tuple[int, int, int, int]) -> str:
    """Cursor ``X, Y``, or a selection ``[(startX x startY) - (slutX x slutY)]``."""
    if len(position) == 4:
        x0, y0, x1, y1 = position
        return f"[({x0} x {y0}) - ({x1} x {y1})]"
    x, y = position
    return f"{x}, {y}"


def format_readout(
    kind: str,
    position: tuple[int, int] | tuple[int, int, int, int],
    rgb: np.ndarray,
    sensor: float | None = None,
    space: str = "sRGB",
) -> tuple[str, str]:
    """Place and color text for the pixel under the mouse, or a rectangle's average.

    The color part is shown centered. For the picture built from the raw file it
    is the selected color space on a 0–255 scale.
    """
    averaged = len(position) == 4
    if kind == "jpeg":
        colors = _jpeg_text(rgb, averaged)
    elif kind == "camera":
        codes = display_codes(np.asarray(rgb, dtype=np.float64), space)
        colors = f"R {int(codes[0])}  G {int(codes[1])}  B {int(codes[2])}"
    else:
        colors = _jpeg_text(rgb, averaged)
    return format_position(position), colors


def _jpeg_text(rgb: np.ndarray, averaged: bool) -> str:
    if averaged:
        return f"R {rgb[0]:.1f}  G {rgb[1]:.1f}  B {rgb[2]:.1f}"
    return f"R {int(round(float(rgb[0])))}  G {int(round(float(rgb[1])))}  B {int(round(float(rgb[2])))}"


def _plane_levels(frame: RawFrame, letter: str, used: set[int]) -> tuple[int, float]:
    for index, channel in enumerate(frame.channel_order):
        if channel == letter and index not in used:
            used.add(index)
            return frame.black_level[index], frame.white_balance[index]
    raise ValueError(f"{letter!r} is not in channel order {frame.channel_order!r}")


def _plane_title(pattern: str, index: int, letter: str) -> str:
    if pattern == "RGGB":
        return ("Red", "Green, red rows", "Green, blue rows", "Blue")[index]
    return f"{letter} {index + 1}"


def _crop(
    pixels: np.ndarray,
    rect: tuple[float, float, float, float] | None,
    origin_x: int,
    origin_y: int,
) -> np.ndarray:
    """Samples of one plane. ``rect`` is in the parent image, origin is this tile."""
    if rect is None:
        return pixels
    left, top, right, bottom = rect
    local = (left - origin_x, top - origin_y, right - origin_x, bottom - origin_y)
    bounds = pixel_bounds(local, pixels.shape[0], pixels.shape[1])
    if bounds is None:
        return pixels[0:0, 0:0]
    x0, y0, x1, y1 = bounds
    return pixels[y0:y1, x0:x1]


def _counts(values: np.ndarray, low: float, high: float) -> np.ndarray:
    if high <= low:
        high = low + 1
    if np.size(values) == 0:
        return np.zeros(_BINS, dtype=np.int64)
    counts, _edges = np.histogram(np.asarray(values).ravel(), bins=_BINS, range=(low, high))
    return counts

