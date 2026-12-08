"""Pattern checks, a missing path, and the local CR3 files in TestImages."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np
import rawpy

from cr3read.__main__ import main
from cr3read.container import format_contents, read_contents
from cr3read.load import ColorPlane, RawFrame, bayer_pattern, color_planes, load_cr3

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


class ColorPlaneTests(unittest.TestCase):
    def test_rggb_quarters(self) -> None:
        bayer = np.arange(16, dtype=np.uint16).reshape(4, 4)
        frame = RawFrame(
            bayer=bayer,
            pattern="RGGB",
            channel_order="RGBG",
            black_level=(0, 0, 0, 0),
            white_level=15,
            white_balance=(1.0, 1.0, 1.0, 1.0),
        )
        red, green_on_red, green_on_blue, blue = color_planes(frame)
        self.assertEqual([plane.name for plane in (red, green_on_red, green_on_blue, blue)], list("RGGB"))
        np.testing.assert_array_equal(red.pixels, [[0, 2], [8, 10]])
        np.testing.assert_array_equal(green_on_red.pixels, [[1, 3], [9, 11]])
        np.testing.assert_array_equal(green_on_blue.pixels, [[4, 6], [12, 14]])
        np.testing.assert_array_equal(blue.pixels, [[5, 7], [13, 15]])
        self.assertIsInstance(red, ColorPlane)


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
                self.assertEqual(frame.rgb_xyz_matrix.shape, (4, 3))
                self.assertGreater(float(np.abs(frame.rgb_xyz_matrix[:3]).sum()), 0.0)
                self.assertEqual(int(frame.bayer.min()), expected["minimum"])
                self.assertEqual(int(frame.bayer.max()), 16383)

    def test_sensor_text_describes_the_frame(self) -> None:
        from cr3read.info import format_frame

        frame = load_cr3(IMAGES / "838A3567.CR3")
        text = f"{format_frame(frame)}\n\n{format_contents(read_contents(IMAGES / '838A3567.CR3'))}"
        self.assertIn("shape: 5488 x 8222", text)
        self.assertIn("pattern: RGGB", text)
        self.assertIn("white balance: (1907.0, 1024.0, 1591.0, 1024.0)", text)
        self.assertIn("contents:", text)
        self.assertIn("THMB", text)

    def test_removed_options_are_rejected(self) -> None:
        for args in (["--show"], ["--npy", "bayer.npy"], ["--dual"]):
            with self.subTest(args=args), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(args)

    def test_dual_shot_is_missing_on_a_normal_cr3(self) -> None:
        with self.assertRaises(rawpy.LibRawRequestForNonexistentImageError):
            load_cr3(IMAGES / "_38A5551.CR3", shot=1)


class ContentsTests(unittest.TestCase):
    def test_lists_previews_in_local_cr3(self) -> None:
        items = read_contents(IMAGES / "_38A5551.CR3")
        by_name = {item.name: item for item in items}
        self.assertEqual(by_name["ftyp"].summary, "File type. Canon CR3 (crx).")
        self.assertEqual((by_name["THMB"].width, by_name["THMB"].height), (160, 120))
        self.assertEqual((by_name["uuid"].width, by_name["uuid"].height), (1620, 1080))
        self.assertEqual((by_name["mdat"].width, by_name["mdat"].height), (8192, 5464))
        text = format_contents(items)
        self.assertIn("XMP text", text)
        self.assertIn("compressed sensor", text)


if __name__ == "__main__":
    unittest.main()
