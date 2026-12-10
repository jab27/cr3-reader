"""Light split between the two halves of a dual-pixel Bayer pair."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from cr3read.color import _TINT, _plane_levels
from cr3read.load import RawFrame, color_planes

GRID_BINS = 64
LEVEL_BINS = 128
_GAMMA = 2.2


@dataclass(frozen=True)
class PlaneSplit:
    """One Bayer color inside the rectangle being measured.

    Intensities are the mean of the black-subtracted counts on samples that
    are above black, as a fraction of white minus black. ``direction`` is the
    mean of ``(A - B) / (A + B)``. ``difference`` is the mean of its absolute
    value.
    """

    name: str
    mean_a: float
    mean_b: float
    direction: float
    difference: float
    lit: int
    samples: int


@dataclass(frozen=True)
class IntensityReport:
    """Numbers and plots for one color and one sensor rectangle.

    ``grid`` counts samples in bins of A (columns) and B (rows). ``clipped``
    counts the samples in those same bins whose B was raised to 0 because A
    was already above A+B. ``levels_a`` and ``levels_b`` count how many
    samples sit at each black-subtracted level between ``levels_low`` and
    ``levels_high``, the intensities present in the rectangle. ``axis_max``
    is white minus black, in counts.
    """

    planes: tuple[PlaneSplit, ...]
    grid: np.ndarray
    clipped: np.ndarray
    levels_a: np.ndarray
    levels_b: np.ndarray
    levels_low: float
    levels_high: float
    axis_max: float


def sample_triple(combined: int, half_a: int, black: int) -> tuple[int, int, int]:
    """Stored Bayer A+B, stored Bayer A, and calculated B as a sensor value.

    B is what remains of A+B once A is removed. Black is added back so the
    three numbers sit on the same scale. When A was already above A+B, B is
    the black level.
    """
    above = max(0, (int(combined) - black) - (int(half_a) - black))
    return int(combined), int(half_a), black + above


def color_choices(pattern: str) -> tuple[str, ...]:
    """Dropdown names for a Bayer pattern. The first name is the default."""
    if pattern == "RGGB":
        return ("Red", "Green(R)", "Green(B)", "Blue")
    return tuple(f"{letter} {index + 1}" for index, letter in enumerate(pattern))


def gray_pair(combined: RawFrame, half_a: RawFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-size gray pictures of A, A+B, and B, black removed, with gamma 2.2.

    Each color uses its own black level. The arrays match the Bayer mosaic.
    """
    _check_pair(combined, half_a)
    height, width = combined.bayer.shape
    gray_a = np.zeros((height, width), dtype=np.uint8)
    gray_ab = np.zeros((height, width), dtype=np.uint8)
    gray_b = np.zeros((height, width), dtype=np.uint8)
    for _name, signal_a, signal_b, signal_sum, _clipped, span, ox, oy in _signals(combined, half_a):
        gray_a[oy::2, ox::2] = _gray(signal_a, span)
        gray_ab[oy::2, ox::2] = _gray(signal_sum, span)
        gray_b[oy::2, ox::2] = _gray(signal_b, span)
    return gray_a, gray_ab, gray_b


def analyze(
    combined: RawFrame,
    half_a: RawFrame,
    color: str | None = None,
    rect: tuple[float, float, float, float] | None = None,
    right: str = "B",
) -> IntensityReport:
    """Measure A against one partner inside a mosaic rectangle.

    ``rect`` is left, top, right, bottom on the Bayer mosaic. ``None`` uses
    the whole sensor. ``right`` is ``"B"`` for calculated B, or ``"AB"`` for
    A+B. Both axes are black-subtracted counts. Calculated B is clipped at 0
    when A was already above A+B, and those samples are counted in ``clipped``.
    The first color is used when ``color`` is omitted.
    """
    _check_pair(combined, half_a)
    if right not in {"B", "AB"}:
        raise ValueError(f"unknown partner {right!r}")
    choices = color_choices(combined.pattern)
    if color is None:
        color = choices[0]
    if color not in choices:
        raise ValueError(f"unknown color {color!r}")
    chosen = choices.index(color)
    planes: list[PlaneSplit] = []
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for index, (name, signal_a, signal_b, signal_sum, clipped, span, ox, oy) in enumerate(
        _signals(combined, half_a)
    ):
        partner = signal_sum if right == "AB" else signal_b
        mark = np.zeros(clipped.shape, dtype=bool) if right == "AB" else clipped
        sample_a, sample_b, sample_clipped = _take(signal_a, partner, mark, rect, ox, oy)
        planes.append(_stats(name, sample_a, sample_b, span))
        if chosen == index:
            parts.append((sample_a, sample_b, sample_clipped, span))
    axis = max((span for _a, _b, _c, span in parts), default=1.0)
    low, high = _level_span(parts)
    grid, clipped_grid, levels_a, levels_b = _accumulate(parts, axis, low, high)
    return IntensityReport(tuple(planes), grid, clipped_grid, levels_a, levels_b, low, high, axis)


def format_report(report: IntensityReport) -> str:
    """Text for the A/B Intensity tab."""
    lines = [
        "A and B are sensor counts with black removed.",
        "Direction is the mean of (A − B) / (A + B). Positive favors A.",
        "Difference is the mean of the absolute direction. 0 is even and 1 is all on one side.",
        "A % and B % are those counts as a percent of white minus black.",
        "Samples at black are left out of the means.",
        "",
        f"{'Plane':<12} {'Direction':>10} {'Difference':>11} {'A %':>8} {'B %':>8}",
    ]
    for plane in (*report.planes, _overall(report.planes)):
        lines.append(
            f"{plane.name:<12} {_signed(plane.direction):>10} {_plain(plane.difference):>11} "
            f"{_percent(plane.mean_a):>8} {_percent(plane.mean_b):>8}"
        )
    return "\n".join(lines)


def plot_image(report: IntensityReport) -> np.ndarray:
    """RGB picture of the A-vs-B bins. Row 0 is the high end of B.

    Every sample is gray, including those whose B was clipped to 0.
    """
    counts = report.grid.astype(np.float32) + report.clipped.astype(np.float32)
    show = np.log1p(counts)
    peak = float(max(show.max(), 1e-6))
    gray = (show / peak * 210).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    return rgb[::-1].astype(np.uint8)


def _signals(combined: RawFrame, half_a: RawFrame):
    used: set[int] = set()
    pairs = zip(color_planes(combined), color_planes(half_a), strict=True)
    for index, (plane_ab, plane_a) in enumerate(pairs):
        black, _balance = _plane_levels(combined, plane_ab.name, used)
        span = float(max(combined.white_level - black, 1))
        signal_a = np.clip(plane_a.pixels.astype(np.float32) - black, 0, None)
        signal_sum = np.clip(plane_ab.pixels.astype(np.float32) - black, 0, None)
        raw_b = signal_sum - signal_a
        clipped = raw_b < 0
        signal_b = np.clip(raw_b, 0, None)
        name = color_choices(combined.pattern)[index]
        yield name, signal_a, signal_b, signal_sum, clipped, span, index % 2, index // 2


def _take(signal_a, signal_b, clipped, rect, ox: int, oy: int):
    if rect is None:
        return signal_a, signal_b, clipped
    left, top, right, bottom = rect
    x0 = max(0, math.ceil((min(left, right) - ox) / 2))
    y0 = max(0, math.ceil((min(top, bottom) - oy) / 2))
    x1 = min(signal_a.shape[1], math.ceil((max(left, right) - ox) / 2))
    y1 = min(signal_a.shape[0], math.ceil((max(top, bottom) - oy) / 2))
    if x0 >= x1 or y0 >= y1:
        empty = signal_a[:0, :0]
        return empty, empty, clipped[:0, :0]
    return signal_a[y0:y1, x0:x1], signal_b[y0:y1, x0:x1], clipped[y0:y1, x0:x1]


def _stats(name: str, signal_a: np.ndarray, signal_b: np.ndarray, span: float) -> PlaneSplit:
    samples = int(signal_a.size)
    light = signal_a + signal_b
    lit = light > 0
    count = int(lit.sum())
    if count == 0:
        return PlaneSplit(name, math.nan, math.nan, math.nan, math.nan, 0, samples)
    direction = np.zeros(signal_a.shape, dtype=np.float32)
    np.divide(signal_a - signal_b, light, out=direction, where=lit)
    return PlaneSplit(
        name,
        float(signal_a[lit].mean()) / span,
        float(signal_b[lit].mean()) / span,
        float(direction[lit].mean()),
        float(np.abs(direction[lit]).mean()),
        count,
        samples,
    )


def _level_span(parts) -> tuple[float, float]:
    """Lowest and highest black-subtracted intensity in the shown samples."""
    low = None
    high = None
    for signal_a, signal_b, _clipped, _span in parts:
        if signal_a.size == 0:
            continue
        for values in (signal_a, signal_b):
            lo = float(values.min())
            hi = float(values.max())
            low = lo if low is None else min(low, lo)
            high = hi if high is None else max(high, hi)
    if low is None:
        return 0.0, 1.0
    if high <= low:
        high = low + 1.0
    return low, high


def _accumulate(parts, axis: float, low: float, high: float):
    grid = np.zeros((GRID_BINS, GRID_BINS), dtype=np.int32)
    clipped_grid = np.zeros((GRID_BINS, GRID_BINS), dtype=np.int32)
    levels_a = np.zeros(LEVEL_BINS, dtype=np.int64)
    levels_b = np.zeros(LEVEL_BINS, dtype=np.int64)
    if axis <= 0:
        axis = 1.0
    scale = GRID_BINS / axis
    for signal_a, signal_b, clipped, _span in parts:
        if signal_a.size == 0:
            continue
        flat_a = signal_a.ravel()
        flat_b = signal_b.ravel()
        flat_clipped = clipped.ravel()
        column = np.clip((flat_a * scale).astype(np.int32), 0, GRID_BINS - 1)
        row = np.clip((flat_b * scale).astype(np.int32), 0, GRID_BINS - 1)
        keep = ~flat_clipped
        np.add.at(grid, (row[keep], column[keep]), 1)
        np.add.at(clipped_grid, (row[flat_clipped], column[flat_clipped]), 1)
        levels_a += np.histogram(flat_a, bins=LEVEL_BINS, range=(low, high))[0]
        levels_b += np.histogram(flat_b, bins=LEVEL_BINS, range=(low, high))[0]
    return grid, clipped_grid, levels_a, levels_b


def _overall(planes: tuple[PlaneSplit, ...]) -> PlaneSplit:
    samples = sum(plane.samples for plane in planes)
    lit = sum(plane.lit for plane in planes)

    def weighted(attr: str) -> float:
        if lit == 0:
            return math.nan
        return sum(getattr(plane, attr) * plane.lit for plane in planes if plane.lit) / lit

    return PlaneSplit("All", weighted("mean_a"), weighted("mean_b"), weighted("direction"), weighted("difference"), lit, samples)


def _gray(signal: np.ndarray, span: float) -> np.ndarray:
    level = np.clip(signal / span, 0, 1)
    return (np.power(level, 1.0 / _GAMMA) * 255).astype(np.uint8)


def tint_gray(gray: np.ndarray, letter: str) -> np.ndarray:
    """Put a Bayer gray plane into the same RGB channel as the Bayer collage."""
    rgb = np.zeros(gray.shape + (3,), dtype=np.uint8)
    rgb[..., _TINT[letter]] = gray
    return rgb


def _check_pair(combined: RawFrame, half_a: RawFrame) -> None:
    if combined.bayer.shape != half_a.bayer.shape:
        raise ValueError(f"Bayer A+B is {combined.bayer.shape} and Bayer A is {half_a.bayer.shape}")
    if combined.pattern != half_a.pattern:
        raise ValueError(f"Bayer A+B is {combined.pattern} and Bayer A is {half_a.pattern}")


def _signed(value: float) -> str:
    if math.isnan(value):
        return "—"
    return f"{value:+.3f}"


def _plain(value: float) -> str:
    if math.isnan(value):
        return "—"
    return f"{value:.3f}"


def _percent(value: float) -> str:
    if math.isnan(value):
        return "—"
    return f"{value * 100:.1f}"
