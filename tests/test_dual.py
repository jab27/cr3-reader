"""A/B light split for dual-pixel Bayer frames."""

from __future__ import annotations

import math
import unittest

import numpy as np

from cr3read.dual import GRID_BINS, analyze, color_choices, format_report, plot_image, sample_triple, tint_gray
from cr3read.load import RawFrame


def _frame(bayer: np.ndarray, black: int = 0, white: int = 1000) -> RawFrame:
    level = (black, black, black, black)
    return RawFrame(
        bayer=bayer,
        pattern="RGGB",
        channel_order="RGBG",
        black_level=level,
        white_level=white,
        white_balance=(1.0, 1.0, 1.0, 1.0),
    )


def _pair(level_a: int, level_b: int, black: int = 0, white: int = 1000) -> tuple[RawFrame, RawFrame]:
    half = _frame(np.full((4, 4), level_a + black, dtype=np.uint16), black, white)
    both = _frame(np.full((4, 4), level_a + level_b + black, dtype=np.uint16), black, white)
    return both, half


def _bin(value: float, axis: float) -> int:
    return min(GRID_BINS - 1, int(value * GRID_BINS / axis))


class TintTests(unittest.TestCase):
    def test_red_uses_only_the_red_channel(self) -> None:
        gray = np.array([[0, 255], [128, 64]], dtype=np.uint8)
        rgb = tint_gray(gray, "R")
        np.testing.assert_array_equal(rgb[:, :, 0], gray)
        self.assertEqual(int(rgb[:, :, 1].sum()), 0)
        self.assertEqual(int(rgb[:, :, 2].sum()), 0)

    def test_green_b_uses_only_the_green_channel(self) -> None:
        gray = np.full((2, 2), 200, dtype=np.uint8)
        rgb = tint_gray(gray, "G")
        np.testing.assert_array_equal(rgb[:, :, 1], gray)
        self.assertEqual(int(rgb[:, :, 0].sum()), 0)
        self.assertEqual(int(rgb[:, :, 2].sum()), 0)


class SampleTripleTests(unittest.TestCase):
    def test_b_is_the_remainder_after_black(self) -> None:
        self.assertEqual(sample_triple(500, 300, 100), (500, 300, 300))

    def test_b_is_black_when_a_exceeds_ab(self) -> None:
        self.assertEqual(sample_triple(400, 600, 100), (400, 600, 100))


class SplitTests(unittest.TestCase):
    def test_even_split_after_black_level(self) -> None:
        both, half = _pair(200, 200, black=100, white=1100)
        report = analyze(both, half)
        self.assertEqual([plane.name for plane in report.planes], ["Red", "Green(R)", "Green(B)", "Blue"])
        for plane in report.planes:
            self.assertAlmostEqual(plane.mean_a, 0.2)
            self.assertAlmostEqual(plane.mean_b, 0.2)
            self.assertAlmostEqual(plane.direction, 0.0)
            self.assertAlmostEqual(plane.difference, 0.0)
            self.assertEqual(plane.lit, 4)
        self.assertEqual(report.axis_max, 1000)
        bin_index = _bin(200, 1000)
        self.assertEqual(int(report.grid[bin_index, bin_index]), 4)
        self.assertEqual(int(report.clipped.sum()), 0)
        np.testing.assert_array_equal(report.levels_a, report.levels_b)
        text = format_report(report)
        self.assertIn("+0.000", text)
        self.assertIn("20.0", text)
        self.assertIn("All", text)

    def test_all_light_on_a_lands_on_the_a_axis(self) -> None:
        both, half = _pair(300, 0, black=100, white=1100)
        report = analyze(both, half)
        plane = report.planes[0]
        self.assertAlmostEqual(plane.mean_a, 0.3)
        self.assertAlmostEqual(plane.mean_b, 0.0)
        self.assertAlmostEqual(plane.direction, 1.0)
        self.assertAlmostEqual(plane.difference, 1.0)
        column = _bin(300, 1000)
        self.assertEqual(int(report.grid[0, column]), 4)
        self.assertGreater(int(report.levels_a.sum()), 0)
        self.assertEqual(int(report.levels_b[0]), 4)

    def test_two_to_one_and_one_to_two_follow_the_reference_lines(self) -> None:
        both, half = _pair(200, 100)
        report = analyze(both, half)
        column = _bin(200, 1000)
        row = _bin(100, 1000)
        self.assertEqual(int(report.grid[row, column]), 4)
        self.assertEqual(row, column // 2)

        both, half = _pair(100, 200)
        report = analyze(both, half)
        column = _bin(100, 1000)
        row = _bin(200, 1000)
        self.assertEqual(int(report.grid[row, column]), 4)
        self.assertEqual(row, min(GRID_BINS - 1, column * 2))

    def test_mixed_frame_has_no_direction_and_a_full_difference(self) -> None:
        half = np.zeros((4, 4), dtype=np.uint16)
        both = np.zeros((4, 4), dtype=np.uint16)
        half[0, 0] = 200
        both[0, 0] = 200
        half[0, 2] = 200
        both[0, 2] = 200
        half[2, 0] = 0
        both[2, 0] = 200
        half[2, 2] = 0
        both[2, 2] = 200
        red = analyze(_frame(both), _frame(half)).planes[0]
        self.assertAlmostEqual(red.direction, 0.0)
        self.assertAlmostEqual(red.difference, 1.0)

    def test_only_red_is_unbalanced(self) -> None:
        half = np.full((4, 4), 100, dtype=np.uint16)
        both = np.full((4, 4), 200, dtype=np.uint16)
        half[0::2, 0::2] = 200
        both[0::2, 0::2] = 200
        report = analyze(_frame(both), _frame(half))
        self.assertAlmostEqual(report.planes[0].direction, 1.0)
        for plane in report.planes[1:]:
            self.assertAlmostEqual(plane.direction, 0.0)
        red = analyze(_frame(both), _frame(half), "Red")
        self.assertAlmostEqual(red.planes[0].direction, 1.0)
        self.assertEqual(int(red.grid.sum()), 4)
        self.assertEqual(color_choices("RGGB"), ("Red", "Green(R)", "Green(B)", "Blue"))

    def test_levels_axis_follows_the_visible_intensities(self) -> None:
        half = np.full((8, 8), 50, dtype=np.uint16)
        both = np.full((8, 8), 100, dtype=np.uint16)
        half[:4, :4] = 400
        both[:4, :4] = 800
        whole = analyze(_frame(both), _frame(half), "Red")
        corner = analyze(_frame(both), _frame(half), "Red", rect=(0, 0, 4, 4))
        self.assertEqual(whole.levels_low, 50)
        self.assertEqual(whole.levels_high, 400)
        self.assertEqual(corner.levels_low, 400)
        self.assertEqual(corner.levels_high, 401)

    def test_a_rectangle_leaves_the_rest_of_the_frame_out(self) -> None:
        half = np.full((8, 8), 100, dtype=np.uint16)
        both = np.full((8, 8), 200, dtype=np.uint16)
        half[:4, :4] = 200
        both[:4, :4] = 200
        corner = analyze(_frame(both), _frame(half), rect=(0, 0, 4, 4))
        whole = analyze(_frame(both), _frame(half))
        self.assertAlmostEqual(corner.planes[0].direction, 1.0)
        self.assertLess(whole.planes[0].direction, 1.0)
        self.assertLess(int(corner.grid.sum()), int(whole.grid.sum()))

    def test_clipped_b_is_counted_apart_from_the_other_samples(self) -> None:
        both, half = _pair(500, 0)
        half_high = _frame(np.full((4, 4), 800, dtype=np.uint16))
        report = analyze(both, half_high)
        plane = report.planes[0]
        self.assertAlmostEqual(plane.mean_b, 0.0)
        self.assertEqual(int(report.grid.sum()), 0)
        self.assertEqual(int(report.clipped.sum()), 4)
        image = plot_image(report)
        self.assertEqual(image.shape[2], 3)
        np.testing.assert_array_equal(image[:, :, 0], image[:, :, 1])

    def test_black_samples_stay_out_of_the_means(self) -> None:
        both, half = _pair(0, 0)
        plane = analyze(both, half).planes[0]
        self.assertEqual(plane.lit, 0)
        self.assertTrue(math.isnan(plane.direction))
        self.assertIn("—", format_report(analyze(both, half)))

    def test_different_shapes_are_rejected(self) -> None:
        half = _frame(np.zeros((4, 4), dtype=np.uint16))
        both = _frame(np.zeros((4, 6), dtype=np.uint16))
        with self.assertRaises(ValueError):
            analyze(both, half)
