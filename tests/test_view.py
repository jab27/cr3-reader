"""View list, clipping, histograms, readout, and loading without a file dialog."""

from __future__ import annotations

import io
import tkinter as tk
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from cr3read.__main__ import main
from cr3read.color import (
    _ADOBE_TO_XYZ,
    _D50_FROM_D65,
    _PROPHOTO_TO_XYZ,
    camera_histograms,
    clip_mask,
    display_codes,
    format_readout,
    linear_colorspace,
    mean_values,
    nearest_linear,
    raw_collage,
    raw_histograms,
)
from cr3read.container import format_contents, read_contents
from cr3read.info import format_frame, read_metadata
from cr3read.load import RawFrame, load_cr3
from cr3read.show import _Viewer, clockwise, rotate_tiles
from cr3read.views import image_views

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "TestImages"


def _frame(bayer: np.ndarray, white: int = 16) -> RawFrame:
    return RawFrame(
        bayer=bayer,
        pattern="RGGB",
        channel_order="RGBG",
        black_level=(0, 0, 0, 0),
        white_level=white,
        white_balance=(1.0, 1.0, 1.0, 1.0),
    )


class ViewListTests(unittest.TestCase):
    def test_raw_color_and_three_jpegs(self) -> None:
        views = image_views(read_contents(IMAGES / "_38A5551.CR3"))
        self.assertEqual([view.key for view in views], ["raw", "camera", "jpeg", "jpeg", "jpeg"])
        self.assertEqual(
            [view.label for view in views],
            ["Bayer-Data", "RAW", "JPEG Mini", "JPEG Mellem", "JPEG Fuld"],
        )
        self.assertEqual(
            [(view.width, view.height) for view in views[2:]],
            [(160, 120), (1620, 1080), (8192, 5464)],
        )
        self.assertNotIn("uuid", views[2].label)
        self.assertNotIn("mdat", views[4].label)


class ClipTests(unittest.TestCase):
    def test_srgb_clips_color_kept_by_wider_spaces(self) -> None:
        # Adobe RGB green is inside Adobe RGB and ProPhoto, and outside sRGB.
        adobe = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        xyz = adobe @ _ADOBE_TO_XYZ.T
        identity = np.eye(3)
        srgb = linear_colorspace(xyz, identity, "sRGB")
        adobe_back = linear_colorspace(xyz, identity, "Adobe RGB")
        prophoto = linear_colorspace(xyz, identity, "ProPhoto RGB")
        self.assertTrue(bool(np.any(clip_mask(srgb))))
        self.assertFalse(bool(np.any(clip_mask(adobe_back))))
        self.assertFalse(bool(np.any(clip_mask(prophoto))))
        np.testing.assert_allclose(adobe_back, adobe, atol=1e-6)
        primary = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        xyz_d50 = primary @ _PROPHOTO_TO_XYZ.T
        xyz_d65 = xyz_d50 @ np.linalg.inv(_D50_FROM_D65).T
        back = linear_colorspace(xyz_d65, identity, "ProPhoto RGB")
        np.testing.assert_allclose(back, primary, atol=1e-6)


class HistogramTests(unittest.TestCase):
    def test_rectangle_counts_only_pixels_inside(self) -> None:
        bayer = np.arange(16, dtype=np.uint16).reshape(4, 4)
        frame = _frame(bayer)
        full = raw_histograms(frame)
        self.assertEqual([name for name, _counts in full], ["Alle", "Rød", "Grøn, røde rækker", "Grøn, blå rækker", "Blå"])
        self.assertEqual(int(full[0][1].sum()), 16)
        self.assertEqual(int(full[1][1].sum()), 4)
        red = np.histogram([0, 2, 8, 10], bins=256, range=(0, 16))[0]
        np.testing.assert_array_equal(full[1][1], red)

        corner = raw_histograms(frame, (0, 0, 2, 2))
        self.assertEqual(int(corner[0][1].sum()), 4)
        self.assertEqual(int(corner[1][1].sum()), 4)
        self.assertEqual(int(corner[2][1].sum()), 0)
        self.assertEqual(int(corner[3][1].sum()), 0)
        self.assertEqual(int(corner[4][1].sum()), 0)

        partial = raw_histograms(frame, (0, 0, 1, 1))
        self.assertEqual(int(partial[1][1].sum()), 1)
        self.assertEqual(int(partial[0][1].sum()), 1)

    def test_colorspace_histogram_uses_display_scale(self) -> None:
        linear = np.array([[[0.18, -0.2, 1.5]]], dtype=np.float32)
        codes = display_codes(linear, "sRGB")
        charts = camera_histograms(codes)
        red_bin = int(codes[0, 0, 0])
        self.assertGreater(red_bin, 80)
        self.assertLess(red_bin, 170)
        self.assertEqual([name for name, _counts in charts], ["Alle", "Rød", "Grøn", "Blå"])
        self.assertEqual(int(charts[1][1][red_bin]), 1)
        self.assertEqual(int(charts[2][1][0]), 1)
        self.assertEqual(int(charts[3][1][255]), 1)
        self.assertEqual(int(charts[0][1].sum()), 3)


class ReadoutTests(unittest.TestCase):
    def test_jpeg_pixel_and_region_average(self) -> None:
        image = np.array(
            [
                [[10, 20, 30], [70, 80, 90]],
                [[0, 0, 0], [0, 0, 0]],
            ],
            dtype=np.uint8,
        )
        self.assertEqual(
            format_readout("jpeg", (1, 0), image[0, 1]),
            ("1, 0", "R 70  G 80  B 90"),
        )
        mean = mean_values(image, (0, 0, 2, 1))
        self.assertEqual(
            format_readout("jpeg", (0, 0, 2, 1), mean),
            ("[(0, 0) - (2, 1)]", "R 40.0  G 50.0  B 60.0"),
        )

    def test_colorspace_values_stay_inside_byte_range(self) -> None:
        place, colors = format_readout("camera", (3, 4), np.array([0.5, -0.1, 1.2]))
        red = int(np.rint((0.5 ** (1 / 2.2)) * 255))
        self.assertEqual(place, "3, 4")
        self.assertEqual(colors, f"R {red}  G 0  B 255")

    def test_raw_pixel_and_region_average(self) -> None:
        frame = _frame(np.arange(16, dtype=np.uint16).reshape(4, 4), white=15)
        rgb, sensor = raw_collage(frame, gamma=False)
        self.assertEqual(tuple(int(channel) for channel in rgb[0, 2]), (0, 17, 0))
        self.assertEqual(int(sensor[0, 2]), 1)
        self.assertEqual(
            format_readout("raw", (2, 0), rgb[0, 2], float(sensor[0, 2])),
            ("2, 0", "R 0  G 17  B 0   sensor 1"),
        )
        mean_rgb = mean_values(rgb, (0, 0, 2, 2))
        mean_sensor = float(mean_values(sensor, (0, 0, 2, 2))[0])
        self.assertEqual(
            format_readout("raw", (0, 0, 2, 2), mean_rgb, mean_sensor),
            ("[(0, 0) - (2, 2)]", "R 85.0  G 0.0  B 0.0   sensor 5.0"),
        )
        toned, same_sensor = raw_collage(frame, gamma=True)
        self.assertFalse(np.array_equal(toned[0, 2], rgb[0, 2]))
        self.assertEqual(int(same_sensor[0, 2]), int(sensor[0, 2]))


class InformationTests(unittest.TestCase):
    def test_pages_for_local_cr3(self) -> None:
        path = IMAGES / "_38A5551.CR3"
        frame = load_cr3(path)
        contents = read_contents(path)
        self.assertIn("indhold:", format_contents(contents))
        self.assertIn("mønster:", format_frame(frame))
        rows = read_metadata(path)
        model = next(row for row in rows if row.identifier == "CMT1:272")
        self.assertEqual(model.description, "Kameramodel")
        self.assertTrue(model.value)
        exposure = next(row for row in rows if row.identifier == "CMT2:33434")
        self.assertEqual(exposure.description, "Lukkertid")
        self.assertEqual(
            next(row for row in rows if row.identifier == "CMT2:36880").description,
            "Tidsforskydning",
        )
        self.assertEqual(
            next(row for row in rows if row.identifier == "CMT3:149").description,
            "Objektiv",
        )
        self.assertTrue(any(not row.identifier.startswith("CMT") for row in rows))

    def test_clockwise_quarter_turn(self) -> None:
        image = np.array([[1, 2], [3, 4]])
        np.testing.assert_array_equal(clockwise(image, 1), [[3, 1], [4, 2]])
        np.testing.assert_array_equal(clockwise(image, 4), image)

    def test_tiles_keep_their_corners(self) -> None:
        image = np.arange(24).reshape(4, 6)
        turned = rotate_tiles(image, 1)
        self.assertEqual(turned.shape, (6, 4))
        np.testing.assert_array_equal(turned[:3, :2], clockwise(image[:2, :3], 1))
        np.testing.assert_array_equal(turned[:3, 2:], clockwise(image[:2, 3:], 1))
        np.testing.assert_array_equal(rotate_tiles(image, 4), image)

    def test_nearest_keeps_the_mosaic_shape(self) -> None:
        frame = RawFrame(
            np.array([[10, 20], [30, 40]], dtype=np.uint16),
            "RGGB",
            "RGBG",
            (0, 0, 0, 0),
            40,
            (1.0, 1.0, 1.0, 1.0),
        )
        rgb = nearest_linear(frame)
        self.assertEqual(rgb.shape, (2, 2, 3))
        self.assertAlmostEqual(float(rgb[0, 0, 0]), 0.25)
        self.assertAlmostEqual(float(rgb[0, 0, 1]), 0.5)


class SizeTests(unittest.TestCase):
    def test_demosaic_updates_the_size_text(self) -> None:
        frame = RawFrame(
            np.array([[10, 20], [30, 40]], dtype=np.uint16),
            "RGGB",
            "RGBG",
            (0, 0, 0, 0),
            40,
            (1.0, 1.0, 1.0, 1.0),
            np.eye(4, 3),
        )
        root = tk.Tk()
        viewer = _Viewer(root, IMAGES / "_38A5551.CR3", frame, (), None, None)
        root.update()
        self.assertNotIn("1:1", viewer.zoom_combo.cget("values"))
        viewer.notebook.select(1)
        root.update()
        self.assertEqual(viewer.resolution.cget("text"), "1 x 1")
        viewer.demo_var.set("Nærmeste nabo")
        viewer._change_demo()
        self.assertEqual(viewer.resolution.cget("text"), "2 x 2")
        root.destroy()


class WindowTests(unittest.TestCase):
    def test_tools_follow_the_tab_and_mini_histogram(self) -> None:
        path = IMAGES / "_38A5551.CR3"
        root = tk.Tk()
        viewer = _Viewer(root, path, load_cr3(path), read_contents(path), None, None)
        root.update()
        self.assertTrue(viewer.gamma_button.winfo_ismapped())
        self.assertFalse(viewer.space_combo.winfo_ismapped())
        self.assertEqual(viewer.mini.find_all(), ())
        before = viewer.display
        tile_h, tile_w = before.shape[0] // 2, before.shape[1] // 2
        viewer._rotate()
        np.testing.assert_array_equal(
            viewer.display[:tile_w, :tile_h],
            clockwise(before[:tile_h, :tile_w], 1),
        )
        viewer.notebook.select(1)
        root.update()
        self.assertEqual(viewer.views[viewer.index].key, "camera")
        self.assertTrue(viewer.space_combo.winfo_ismapped())
        self.assertTrue(viewer.demo_combo.winfo_ismapped())
        self.assertFalse(viewer.gamma_button.winfo_ismapped())
        self.assertTrue(viewer.mini.find_all())
        names = [viewer.notebook.tab(tab, "text") for tab in viewer.notebook.tabs()]
        viewer.notebook.select(names.index("Råbillede"))
        root.update()
        self.assertEqual(viewer.notebook.tab(viewer.notebook.select(), "text"), "Råbillede")
        self.assertFalse(viewer.rotate_button.winfo_ismapped())
        self.assertEqual(str(viewer.zoom_combo.cget("state")), "disabled")
        root.destroy()


class OpenPathTests(unittest.TestCase):
    def test_known_path_does_not_open_dialog(self) -> None:
        def fail():
            raise AssertionError("filvælgeren blev åbnet")

        buffer = io.StringIO()
        with redirect_stdout(buffer):
            main([str(IMAGES / "838A3567.CR3")], pick_path=fail)
        self.assertIn("form: 5488 x 8222", buffer.getvalue())

    def test_cancel_leaves_without_error(self) -> None:
        main([], pick_path=lambda: None)


if __name__ == "__main__":
    unittest.main()
