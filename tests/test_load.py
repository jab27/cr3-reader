"""Tests that do not need a CR3 file."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from cr3read.load import bayer_pattern, load_cr3


class BayerPatternTests(unittest.TestCase):
    def test_rggb_from_libraw_indexes(self) -> None:
        raw_pattern = np.array([[0, 1], [3, 2]])
        self.assertEqual(bayer_pattern("RGBG", raw_pattern), "RGGB")

    def test_bggr(self) -> None:
        raw_pattern = np.array([[2, 1], [3, 0]])
        self.assertEqual(bayer_pattern("RGBG", raw_pattern), "BGGR")


class LoadCr3Tests(unittest.TestCase):
    def test_missing_file(self) -> None:
        missing = Path("does-not-exist.CR3")
        with self.assertRaises(FileNotFoundError):
            load_cr3(missing)


if __name__ == "__main__":
    unittest.main()
