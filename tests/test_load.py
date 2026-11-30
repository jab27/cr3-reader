"""Pattern checks, a missing path, and the local CR3 files in TestImages."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from cr3read.__main__ import main
from cr3read.load import bayer_pattern, load_cr3

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "TestImages"

# White balance and the darkest visible sample differ between the two files.
EXPECTED = {
    "838A3567.CR3": {
        "white_balance": (1907.0, 1024.0, 1591.0, 1024.0),
        "minimum": 510,
    },
    "_38A5551.CR3": {
        "white_balance": (2001.0, 1024.0, 1507.0, 1024.0),
        "minimum": 520,
    },
}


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

    def test_local_cr3_files(self) -> None:
        names = {path.name for path in IMAGES.glob("*.CR3")}
        self.assertEqual(names, set(EXPECTED), f"expected CR3 files in {IMAGES}")
        for name, expected in EXPECTED.items():
            with self.subTest(name=name):
                frame = load_cr3(IMAGES / name)
                self.assertEqual(frame.bayer.shape, (5488, 8222))
                self.assertEqual(frame.bayer.dtype, np.uint16)
                self.assertTrue(frame.bayer.flags["OWNDATA"])
                self.assertEqual(frame.pattern, "RGGB")
                self.assertEqual(frame.channel_order, "RGBG")
                self.assertEqual(frame.black_level, (512, 512, 512, 512))
                self.assertEqual(frame.white_level, 16383)
                self.assertEqual(frame.white_balance, expected["white_balance"])
                self.assertEqual(int(frame.bayer.min()), expected["minimum"])
                self.assertEqual(int(frame.bayer.max()), 16383)

    def test_cli_prints_visible_frame(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            main([str(IMAGES / "838A3567.CR3")])
        text = buffer.getvalue()
        self.assertIn("form: 5488 x 8222", text)
        self.assertIn("mønster: RGGB", text)
        self.assertIn("hvidbalance: (1907.0, 1024.0, 1591.0, 1024.0)", text)


if __name__ == "__main__":
    unittest.main()
