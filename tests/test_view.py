"""View list, clipping, histograms, readout, and loading without a file dialog."""

from __future__ import annotations

import io
import tempfile
import threading
import time
import tkinter as tk
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

from cr3read.__main__ import main
from cr3read.color import (
    _ADOBE_TO_XYZ,
    _D50_FROM_D65,
    _PROPHOTO_TO_XYZ,
    camera_histograms,
    apply_clip,
    camera_to_xyz_matrix,
    clip_mask,
    display_codes,
    format_readout,
    linear_colorspace,
    mean_values,
    nearest_linear,
    plane_black,
    sensor_fraction,
    raw_collage,
    raw_histograms,
)
from cr3read.container import format_contents, has_dual_raw, read_contents
from cr3read.info import MetadataRow, format_frame, read_metadata
from cr3read.load import RawFrame, load_cr3
from cr3read.show import _Viewer, _ab_same_place, clockwise, rotate_tiles
from cr3read.views import ImageView, image_views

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
            ["Bayer", "RAW", "JPEG Mini", "JPEG Medium", "JPEG Full"],
        )
        self.assertEqual(
            [(view.width, view.height) for view in views[2:]],
            [(160, 120), (1620, 1080), (8192, 5464)],
        )
        self.assertNotIn("uuid", views[2].label)
        self.assertNotIn("mdat", views[4].label)
        dual = image_views((), dual=True)
        self.assertEqual(
            [view.label for view in dual],
            ["Bayer A+B", "Bayer A", "RAW A+B", "RAW A"],
        )

    def test_track_five_marks_a_dual_file(self) -> None:
        def box(name: bytes, payload: bytes) -> bytes:
            return (8 + len(payload)).to_bytes(4, "big") + name + payload

        def ccdt(track: int) -> bytes:
            payload = (0).to_bytes(8, "big") + (0).to_bytes(4, "big") + track.to_bytes(4, "big")
            return box(b"CCDT", payload)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dual = folder / "dual.CR3"
            plain = folder / "plain.CR3"
            dual.write_bytes(box(b"ftyp", b"crx ") + box(b"moov", ccdt(5)))
            plain.write_bytes(box(b"ftyp", b"crx ") + box(b"moov", ccdt(3)))
            self.assertTrue(has_dual_raw(dual))
            self.assertFalse(has_dual_raw(plain))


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
        self.assertEqual([name for name, _counts in full], ["All", "Red", "Green, red rows", "Green, blue rows", "Blue"])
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
        self.assertEqual([name for name, _counts in charts], ["All", "Red", "Green", "Blue"])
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
            ("[(0 x 0) - (2 x 1)]", "R 40.0  G 50.0  B 60.0"),
        )

    def test_colorspace_values_stay_inside_byte_range(self) -> None:
        place, colors = format_readout("camera", (3, 4), np.array([0.5, -0.1, 1.2]))
        red = int(np.rint((0.5 ** (1 / 2.2)) * 255))
        self.assertEqual(place, "3, 4")
        self.assertEqual(colors, f"R {red}  G 0  B 255")

    def test_raw_pixel_and_region_average(self) -> None:
        frame = _frame(np.arange(16, dtype=np.uint16).reshape(4, 4), white=15)
        rgb, sensor, _marks = raw_collage(frame, gamma=False)
        self.assertEqual(tuple(int(channel) for channel in rgb[0, 2]), (0, 17, 0))
        self.assertEqual(int(sensor[0, 2]), 1)
        self.assertEqual(
            format_readout("raw", (2, 0), rgb[0, 2], float(sensor[0, 2])),
            ("2, 0", "R 0  G 17  B 0"),
        )
        mean_rgb = mean_values(rgb, (0, 0, 2, 2))
        self.assertEqual(
            format_readout("raw", (0, 0, 2, 2), mean_rgb),
            ("[(0 x 0) - (2 x 2)]", "R 85.0  G 0.0  B 0.0"),
        )
        self.assertEqual(sensor_fraction(1, 0, 15), 1 / 15)
        self.assertEqual(sensor_fraction(-3, 0, 15), 0.0)
        self.assertEqual(sensor_fraction(40, 0, 15), 1.0)
        self.assertEqual(plane_black(frame, 0), 0)
        toned, same_sensor, _same_marks = raw_collage(frame, gamma=True)
        self.assertFalse(np.array_equal(toned[0, 2], rgb[0, 2]))
        self.assertEqual(int(same_sensor[0, 2]), int(sensor[0, 2]))


class InformationTests(unittest.TestCase):
    def test_pages_for_local_cr3(self) -> None:
        path = IMAGES / "_38A5551.CR3"
        frame = load_cr3(path)
        contents = read_contents(path)
        self.assertIn("contents:", format_contents(contents))
        self.assertIn("pattern:", format_frame(frame))
        rows = read_metadata(path)
        exposure = next(
            row for row in rows if row.description == "Exposure Time" and row.value == "1/25"
        )
        self.assertIn(":", exposure.identifier)
        self.assertFalse(exposure.value.isdigit())
        self.assertFalse(
            any(row.identifier.split(":", 1)[0] in {"File", "System", "ExifTool"} for row in rows)
        )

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
        viewer.wait_idle(root)
        self.assertNotIn("1:1", viewer.zoom_combo.cget("values"))
        shown = Path(viewer.folder_tree.selection()[0])
        self.assertTrue(shown.is_absolute())
        self.assertEqual(shown, (IMAGES / "_38A5551.CR3").parent.resolve())
        viewer.notebook.select(1)
        viewer.wait_idle(root)
        self.assertEqual(viewer.resolution.cget("text"), "1 x 1")
        viewer.demo_var.set("Nearest neighbor")
        viewer._change_demo()
        viewer.wait_idle(root)
        self.assertEqual(viewer.resolution.cget("text"), "2 x 2")
        root.destroy()


class WindowTests(unittest.TestCase):
    def test_tools_follow_the_tab_and_mini_histogram(self) -> None:
        path = IMAGES / "_38A5551.CR3"
        root = tk.Tk()
        viewer = _Viewer(root, path, load_cr3(path), read_contents(path), None, None)
        viewer.wait_idle(root)
        self.assertTrue(viewer.gamma_button.winfo_ismapped())
        self.assertTrue(viewer.canvas.find_withtag("rotate"))
        self.assertFalse(hasattr(viewer, "rotate_button"))
        viewer._open_histogram()
        self.assertIsNone(viewer.histogram_window)
        self.assertFalse(viewer.space_combo.winfo_ismapped())
        self.assertTrue(viewer.mini.find_all())
        self.assertEqual(viewer.mini.cget("bg"), "#252525")
        self.assertEqual(str(viewer.expand_hist.cget("relief")), "flat")
        self.assertEqual(viewer.expand_hist.cget("bg"), "#252525")
        before = viewer.display
        tile_h, tile_w = before.shape[0] // 2, before.shape[1] // 2
        viewer._rotate()
        np.testing.assert_array_equal(
            viewer.display[:tile_w, :tile_h],
            clockwise(before[:tile_h, :tile_w], 1),
        )
        place, colors, sensor, black = viewer._pixel_text(0, 0)
        viewer._set_readout(place, colors, sensor, black)
        self.assertEqual(viewer.sensor_line.master, viewer.resolution.master)
        self.assertEqual(int(viewer.resolution.grid_info()["column"]), 0)
        self.assertEqual(int(viewer.sensor_line.grid_info()["column"]), 1)
        texts = [
            viewer.sensor_line.itemcget(item, "text")
            for item in viewer.sensor_line.find_all()
            if viewer.sensor_line.type(item) == "text"
        ]
        self.assertEqual(texts[0], "Sensor:")
        self.assertEqual(texts[1], str(int(round(sensor))))
        self.assertEqual(
            set(texts),
            {"Sensor:", str(int(round(sensor))), str(black), str(viewer.frame.white_level)},
        )
        viewer.selection = (0, 0, 2, 2)
        viewer._set_readout(place, colors, sensor=1000.5, black=black)
        mean_texts = [
            viewer.sensor_line.itemcget(item, "text")
            for item in viewer.sensor_line.find_all()
            if viewer.sensor_line.type(item) == "text"
        ]
        self.assertEqual(mean_texts[1], "1000.5")
        viewer.selection = None
        self.assertNotIn("sensor", colors)

        def mark_types(value: float) -> set[str]:
            viewer._set_readout("0, 0", "R 0", sensor=value, black=512)
            return {viewer.sensor_line.type(item) for item in viewer.sensor_line.find_all()}

        self.assertIn("polygon", mark_types(0))
        self.assertIn("polygon", mark_types(viewer.frame.white_level))
        self.assertNotIn("polygon", mark_types(1000))
        viewer.notebook.select(1)
        viewer.wait_idle(root)
        self.assertEqual(viewer.views[viewer.index].key, "camera")
        self.assertEqual(viewer.sensor_line.find_all(), ())
        self.assertTrue(viewer.resolution.cget("text"))
        self.assertTrue(viewer.space_combo.winfo_ismapped())
        self.assertTrue(viewer.demo_combo.winfo_ismapped())
        self.assertFalse(viewer.gamma_button.winfo_ismapped())
        self.assertTrue(viewer.mini.find_all())
        viewer._open_histogram()
        self.assertIsNotNone(viewer.histogram_window)
        viewer.histogram_window.close()
        viewer.mini.event_generate("<Button-1>")
        root.update()
        self.assertIsNotNone(viewer.histogram_window)
        jpeg = next(index for index, view in enumerate(viewer.views) if view.key == "jpeg")
        viewer.notebook.select(jpeg)
        viewer.wait_idle(root)
        self.assertIsNotNone(viewer.histogram_window)
        self.assertTrue(viewer.current_histograms())
        viewer.notebook.select(0)
        viewer.wait_idle(root)
        self.assertIsNone(viewer.histogram_window)
        names = [viewer.notebook.tab(tab, "text") for tab in viewer.notebook.tabs()]
        viewer.notebook.select(names.index("Sensor"))
        root.update()
        self.assertEqual(viewer.notebook.tab(viewer.notebook.select(), "text"), "Sensor")
        self.assertEqual(str(viewer.zoom_combo.cget("state")), "disabled")
        self.assertIs(viewer.zoom_combo.master, viewer.place_label.master)
        self.assertEqual(int(viewer.zoom_combo.grid_info()["column"]), 2)
        self.assertIn("e", str(viewer.zoom_combo.grid_info()["sticky"]))
        root.destroy()

    def test_folder_path_is_absolute(self) -> None:
        root = tk.Tk()
        viewer = _Viewer(root, None, None, (), None, None)
        viewer._fill_files(Path("."))
        shown = Path(viewer.folder_tree.selection()[0])
        self.assertTrue(shown.is_absolute())
        self.assertEqual(shown, Path.cwd().resolve())
        names = viewer.file_list.get(0, tk.END)
        self.assertNotIn("..", names)
        for name in names:
            self.assertTrue((shown / name).is_file())
        root.destroy()

    def test_f5_refreshes_files_and_folders(self) -> None:
        root = tk.Tk()
        viewer = _Viewer(root, None, None, (), None, None)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            viewer._fill_files(folder)
            viewer._populate_children(folder)
            self.assertEqual(viewer.folder_tree.get_children(viewer._folder_iid(folder)), ())
            extra = folder / "ny-mappe"
            extra.mkdir()
            (folder / "billede.CR3").write_bytes(b"")
            (folder / "note.txt").write_bytes(b"")
            self.assertTrue(viewer.folder_tree.bind("<F5>"))
            self.assertTrue(viewer.file_list.bind("<F5>"))
            self.assertIn("_refresh_lists", viewer.root.bind_all("<F5>"))
            viewer._refresh_lists()
            self.assertEqual(viewer.file_list.get(0, tk.END), ("billede.CR3",))
            self.assertIn(
                viewer._folder_iid(extra),
                viewer.folder_tree.get_children(viewer._folder_iid(folder)),
            )
            extra.rmdir()
            (folder / "billede.CR3").unlink()
            viewer._refresh_lists()
            self.assertEqual(viewer.file_list.get(0, tk.END), ())
            self.assertEqual(viewer.folder_tree.get_children(viewer._folder_iid(folder)), ())
        root.destroy()

    def test_spinner_sits_on_the_canvas(self) -> None:
        root = tk.Tk()
        viewer = _Viewer(root, None, None, (), None, None)
        viewer._show_spinner()
        root.update()
        self.assertIs(viewer.spinner.master, viewer.canvas)
        self.assertEqual(viewer.spinner.winfo_manager(), "place")
        viewer._hide_spinner()
        root.update()
        self.assertEqual(viewer.spinner.winfo_manager(), "")
        viewer.notebook.add(viewer.ab_frame, text="A/B Intensity")
        viewer.notebook.select(viewer.notebook.tabs()[-1])
        viewer._show_spinner()
        root.update()
        self.assertIs(viewer.spinner.master, viewer.ab_canvas)
        self.assertEqual(viewer.spinner.winfo_manager(), "place")
        viewer._hide_spinner()
        root.destroy()


class OverlayTests(unittest.TestCase):
    def test_red_follows_the_mask_and_leaves_the_stored_picture(self) -> None:
        source = np.zeros((2, 2, 3), dtype=np.uint8)
        source[0, 0] = (10, 20, 30)
        source[0, 1] = (1, 2, 3)
        mask = np.array([[True, False], [False, True]])
        painted = apply_clip(source, mask)
        self.assertEqual(tuple(painted[0, 0]), (255, 0, 0))
        self.assertEqual(tuple(painted[0, 1]), (1, 2, 3))
        self.assertEqual(tuple(source[0, 0]), (10, 20, 30))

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
        viewer.wait_idle(root)
        viewer.notebook.select(1)
        viewer.wait_idle(root)
        matrix = camera_to_xyz_matrix(np.eye(4, 3))
        xyz = np.array([0.0, 1.0, 0.0], dtype=np.float64) @ _ADOBE_TO_XYZ.T
        camera = xyz @ np.linalg.inv(matrix.T)
        viewer.camera_linear = np.asarray(camera, dtype=np.float32).reshape(1, 1, 3)
        viewer.space_var.set("sRGB")
        viewer._change_color()
        viewer.wait_idle(root)
        self.assertTrue(bool(viewer.clip_mask[0, 0]))
        stored = viewer._base_display.copy()
        viewer.scale = 1
        viewer.offset = (0, 0)
        viewer.clip_var.set(True)
        viewer._toggle_clip()
        np.testing.assert_array_equal(viewer._base_display, stored)
        self.assertEqual(tuple(viewer._viewport(1, 1)[0, 0]), (255, 0, 0))
        viewer.space_var.set("Adobe RGB")
        viewer._change_color()
        viewer.wait_idle(root)
        self.assertFalse(bool(viewer.clip_mask[0, 0]))
        viewer.clip_var.set(True)
        viewer.scale = 1
        viewer.offset = (0, 0)
        plain = viewer._viewport(1, 1)
        np.testing.assert_array_equal(plain, viewer._base_display)
        root.destroy()

    def test_bayer_clip_is_weak_for_a_partial_cell_and_strong_when_all_four_clip(self) -> None:
        mosaic = np.array(
            [
                [0, 8],
                [8, 8],
                [0, 0],
                [0, 0],
                [16, 0],
                [0, 16],
            ],
            dtype=np.uint16,
        )
        frame = _frame(mosaic, white=16)
        _rgb, _sensor, plain = raw_collage(frame, gamma=False)
        _toned, _sensor, toned = raw_collage(frame, gamma=True)
        np.testing.assert_array_equal(plain, toned)
        root = tk.Tk()
        viewer = _Viewer(root, IMAGES / "_38A5551.CR3", frame, (), None, None)
        viewer.wait_idle(root)
        self.assertTrue(viewer.clip_button.winfo_ismapped())
        stored = viewer._base_display.copy()
        viewer.scale = 1
        viewer.offset = (0.0, 0.0)
        viewer.clip_var.set(True)
        viewer._toggle_clip()
        shown = viewer._viewport(2, 6)
        self.assertEqual(tuple(shown[0, 0]), (88, 0, 128))
        np.testing.assert_array_equal(shown[0, 1], stored[0, 1])
        self.assertEqual(tuple(shown[1, 0]), (176, 0, 255))
        self.assertEqual(tuple(shown[1, 1]), (176, 0, 255))
        self.assertEqual(tuple(shown[2, 0]), (255, 221, 51))
        self.assertEqual(tuple(shown[2, 1]), (176, 0, 255))
        np.testing.assert_array_equal(viewer._base_display, stored)
        root.destroy()

    def test_a_cancelled_job_does_not_replace_the_picture(self) -> None:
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
        viewer.wait_idle(root)
        kept = viewer.display.copy()
        started = threading.Event()

        def work(cancel):
            started.set()
            while not cancel.is_set():
                time.sleep(0.01)
            return "forkastet"

        def done(_result) -> None:
            viewer.display = np.zeros((1, 1, 3), dtype=np.uint8)

        viewer._begin_job(work, done)
        self.assertTrue(started.wait(2))
        viewer._cancel_current()
        viewer.wait_idle(root)
        np.testing.assert_array_equal(viewer.display, kept)
        root.destroy()


class OpenPathTests(unittest.TestCase):
    def test_known_path_opens_the_window_without_a_dialog(self) -> None:
        def fail():
            raise AssertionError("the file dialog opened")

        shown = {}

        def fake_show(path, frame, contents, pick_path=None, on_loaded=None):
            shown["name"] = Path(path).name
            shown["shape"] = frame.bayer.shape
            self.assertIn("THMB", format_contents(contents))

        buffer = io.StringIO()
        with redirect_stdout(buffer), patch("cr3read.__main__.show_images", fake_show):
            main([str(IMAGES / "838A3567.CR3")], pick_path=fail)
        self.assertEqual(shown["name"], "838A3567.CR3")
        self.assertEqual(shown["shape"], (5488, 8222))
        self.assertEqual(buffer.getvalue(), "")

    def test_cancel_leaves_without_error(self) -> None:
        main([], pick_path=lambda: None)


def _line_texts(canvas) -> list[str]:
    return [canvas.itemcget(item, "text") for item in canvas.find_all() if canvas.type(item) == "text"]


def _ab_fraction(viewer: _Viewer) -> tuple[float, float, float, float]:
    shown = viewer._ab_shown_layers()
    height, width = shown[0].shape
    canvas_w, canvas_h = viewer._ab_canvas_size()
    center_x = viewer.offset[0] + canvas_w / (2 * viewer.scale)
    center_y = viewer.offset[1] + canvas_h / (2 * viewer.scale)
    return (
        center_x / width,
        center_y / height,
        (canvas_w / viewer.scale) / width,
        (canvas_h / viewer.scale) / height,
    )


def _view_fraction(viewer: _Viewer) -> tuple[float, float, float, float]:
    height, width = viewer.display.shape[:2]
    canvas_w, canvas_h = viewer._canvas_size()
    center_x, center_y = viewer._to_image(canvas_w / 2, canvas_h / 2)
    return (
        center_x / width,
        center_y / height,
        (canvas_w / viewer.scale) / width,
        (canvas_h / viewer.scale) / height,
    )


class HoldTests(unittest.TestCase):
    def test_zoom_place_metadata_and_help(self) -> None:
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
        viewer.wait_idle(root)
        names = [viewer.notebook.tab(tab, "text") for tab in viewer.notebook.tabs()]
        self.assertEqual(names[-1], "Help")
        self.assertNotIn("A/B", names)
        page = viewer.help_text.get("1.0", "end")
        for word in ("8 December 2026", "F5", "Ctrl+0", "Zoom", "Selection", "RGB"):
            self.assertIn(word, page)

        long_value = "a" * 400 + "NEEDLE"
        viewer._metadata_rows = (
            MetadataRow("Exif:Short", "Short name", "brief"),
            MetadataRow("Exif:Long", "Long name", long_value),
        )
        viewer._metadata_error = None
        viewer.meta_filter.set("needle")
        self.assertEqual(viewer.meta_table.get_children(), ("1",))
        shown = viewer.meta_table.item("1", "values")
        self.assertEqual(shown[3], "Show")
        self.assertNotIn("NEEDLE", shown[2])
        viewer.meta_filter.set("short name")
        self.assertEqual(viewer.meta_table.get_children(), ("0",))
        self.assertEqual(viewer.meta_table.item("0", "values")[3], "")
        viewer.meta_filter.set("Exif:Long")
        self.assertEqual(viewer.meta_table.get_children(), ("1",))
        viewer.meta_filter.set("zzz")
        self.assertEqual(viewer.meta_table.get_children(), ())
        viewer._open_metadata(viewer._metadata_rows[1])
        self.assertIn("NEEDLE", viewer.metadata_text.get("1.0", "end"))
        viewer._close_metadata()

        viewer.notebook.select(0)
        viewer.fitted = False
        viewer.scale = 3
        viewer.root.event_generate("<Control-Key-0>")
        root.update()
        self.assertEqual(viewer.zoom_var.get(), "Fit")
        self.assertTrue(viewer.fitted)
        viewer.root.event_generate("<Control-Key-1>")
        root.update()
        self.assertEqual(viewer.zoom_var.get(), "100 %")
        self.assertAlmostEqual(viewer.scale, 1.0)
        self.assertFalse(viewer.fitted)

        viewer.display = np.zeros((80, 160, 3), dtype=np.uint8)
        viewer.fitted = False
        viewer.scale = 4
        viewer.offset = (20.0, 10.0)
        full = _view_fraction(viewer)
        viewer._remember_view()
        viewer.display = np.zeros((40, 80, 3), dtype=np.uint8)
        viewer._restore_view()
        medium = _view_fraction(viewer)
        for start, end in zip(full, medium, strict=True):
            self.assertAlmostEqual(start, end, places=5)

        viewer.notebook.select(1)
        viewer.wait_idle(root)
        viewer.fitted = False
        viewer.scale = 8
        viewer.offset = (0.2, 0.1)
        before_demo = _view_fraction(viewer)
        viewer.demo_var.set("Nearest neighbor")
        viewer._change_demo()
        viewer.wait_idle(root)
        after_demo = _view_fraction(viewer)
        for start, end in zip(before_demo, after_demo, strict=True):
            self.assertAlmostEqual(start, end, places=5)
        self.assertFalse(viewer.fitted)

        viewer.fitted = False
        viewer.scale = 6
        viewer.offset = (0.3, 0.2)
        viewer._select(0)
        viewer.wait_idle(root)
        self.assertFalse(viewer.fitted)
        self.assertAlmostEqual(viewer.scale, 6.0, places=5)
        self.assertAlmostEqual(viewer.offset[0], 0.3, places=5)
        self.assertAlmostEqual(viewer.offset[1], 0.2, places=5)
        root.destroy()


def _jpeg(width: int, height: int) -> bytes:
    image = Image.new("RGB", (width, height), (20, 30, 40))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


class RelativeZoomTests(unittest.TestCase):
    def test_jpeg_tabs_keep_the_visible_fraction(self) -> None:
        frame = RawFrame(
            np.array([[10, 20], [30, 40]], dtype=np.uint16),
            "RGGB",
            "RGBG",
            (0, 0, 0, 0),
            40,
            (1.0, 1.0, 1.0, 1.0),
        )
        root = tk.Tk()
        viewer = _Viewer(root, IMAGES / "_38A5551.CR3", frame, (), None, None)
        viewer.wait_idle(root)
        viewer.views = (
            ImageView("jpeg", "JPEG Mini", _jpeg(80, 40), 80, 40),
            ImageView("jpeg", "JPEG Full", _jpeg(320, 160), 320, 160),
        )
        viewer.index = 0
        viewer._rebuild_tabs("JPEG Mini")
        viewer._show_current()
        viewer.fitted = False
        viewer.scale = 4
        viewer.offset = (10.0, 4.0)
        viewer._render()
        canvas_w = viewer._canvas_size()[0]

        def width_fraction(scale: float, image_width: int) -> float:
            return (canvas_w / scale) / image_width

        before = width_fraction(viewer.scale, 80)
        viewer.notebook.select(1)
        root.update()
        self.assertAlmostEqual(width_fraction(viewer.scale, 320), before, places=5)
        self.assertAlmostEqual(viewer.scale, 1.0, places=5)
        viewer.notebook.select(0)
        root.update()
        self.assertAlmostEqual(width_fraction(viewer.scale, 80), before, places=5)
        self.assertAlmostEqual(viewer.scale, 4.0, places=5)
        root.destroy()


class ColorPlaceTests(unittest.TestCase):
    def test_switching_bayer_color_keeps_the_same_place(self) -> None:
        offset, scale = _ab_same_place(0, 1, (10.0, 15.0), 4.0)
        self.assertAlmostEqual(scale, 4.0)
        self.assertAlmostEqual(offset[0], 9.5)
        self.assertAlmostEqual(offset[1], 15.0)
        back, back_scale = _ab_same_place(1, 0, offset, scale)
        self.assertAlmostEqual(back_scale, 4.0)
        self.assertAlmostEqual(back[0], 10.0)
        self.assertAlmostEqual(back[1], 15.0)


class SplitTabTests(unittest.TestCase):
    def test_ab_tab_shows_the_split(self) -> None:
        black = (100, 100, 100, 100)
        half = RawFrame(
            np.full((4, 4), 300, dtype=np.uint16),
            "RGGB",
            "RGBG",
            black,
            1100,
            (1.0, 1.0, 1.0, 1.0),
        )
        both = RawFrame(
            np.full((4, 4), 500, dtype=np.uint16),
            "RGGB",
            "RGBG",
            black,
            1100,
            (1.0, 1.0, 1.0, 1.0),
        )
        root = tk.Tk()
        with patch("cr3read.show.has_dual_raw", return_value=True):
            viewer = _Viewer(root, IMAGES / "_38A5551.CR3", both, (), None, None)
        viewer.wait_idle(root)
        names = [viewer.notebook.tab(tab, "text") for tab in viewer.notebook.tabs()]
        self.assertEqual(names[2], "A/B Intensity")
        self.assertEqual(names[1], "Bayer A")
        viewer.frame = both
        viewer.dual_frame = half
        with patch("cr3read.show.load_cr3", side_effect=AssertionError("the file was read again")):
            viewer.notebook.select(names.index("A/B Intensity"))
            viewer.wait_idle(root)
            self.assertIsNone(viewer._ab_last_rect)
            self.assertEqual(list(viewer.ab_color_box["values"]), ["Red", "Green(R)", "Green(B)", "Blue"])
            self.assertEqual(int(viewer.ab_zoom_combo.grid_info()["column"]), 2)
            self.assertIn("e", str(viewer.ab_zoom_combo.grid_info()["sticky"]))
            self.assertEqual(str(viewer.ab_zoom_combo.cget("state")), "readonly")
            viewer.zoom_var.set("50 %")
            viewer._choose_zoom()
            self.assertAlmostEqual(viewer.scale, 0.5)
            self.assertFalse(viewer.fitted)
            viewer._ab_zoom_at(20, 20, 4)
            deadline = time.time() + 2
            while time.time() < deadline and viewer._ab_last_rect is None:
                root.update()
                time.sleep(0.02)
            viewer.wait_idle(root)
        self.assertFalse(hasattr(viewer, "ab_text"))
        self.assertEqual(list(viewer.ab_layer_box["values"]), ["AB-bayer", "B-calculated"])
        self.assertIsNotNone(viewer._ab_photo)
        self.assertIsNotNone(viewer._ab_last_rect)
        root.destroy()

    def test_readout_shows_the_sensor_lines(self) -> None:
        root, viewer = _split_viewer()
        viewer.wait_idle(root)
        viewer.notebook.select(2)
        viewer.wait_idle(root)
        viewer.fitted = False
        viewer.scale = 1.0
        viewer.offset = (0.0, 0.0)
        viewer._ab_show_sample(0.5, 0.5)
        self.assertEqual(viewer.ab_place.cget("text"), "0 x 0")
        self.assertNotIn("Divider", viewer.ab_place.cget("text"))
        self.assertEqual(_line_texts(viewer.ab_sensor_ab), ["AB", "500", "100", "1100"])
        self.assertEqual(_line_texts(viewer.ab_sensor_a), ["A", "300", "100", "1100"])
        self.assertEqual(_line_texts(viewer.ab_sensor_b), ["B", "300", "100", "1100"])
        for sensor in (viewer.ab_sensor_ab, viewer.ab_sensor_a, viewer.ab_sensor_b):
            self.assertEqual(int(sensor.grid_info()["column"]), 1)
            self.assertEqual(int(sensor.cget("height")), 22)
        self.assertEqual(int(viewer.ab_place.grid_info()["column"]), 0)
        self.assertEqual(viewer.ab_plot.master.pack_info()["side"], "right")
        self.assertEqual(int(viewer.ab_plot.cget("width")), 320)
        self.assertEqual(int(viewer.ab_plot.cget("height")), 360)
        self.assertEqual(int(viewer.ab_levels.cget("width")), 320)
        self.assertEqual(int(viewer.ab_levels.cget("height")), 120)
        viewer.ab_layer.set("AB-bayer")
        viewer._ab_layer_changed()
        self.assertEqual(viewer.ab_sensor_b.grid_info(), {})
        viewer.ab_layer.set("B-calculated")
        viewer._ab_layer_changed()
        viewer.wait_idle(root)
        self.assertEqual(int(viewer.ab_sensor_b.grid_info()["column"]), 1)
        viewer.turns = 1
        viewer._ab_show_sample(1.5, 0.5)
        self.assertEqual(viewer.ab_place.cget("text"), "0 x 0")
        root.destroy()

    def test_zoom_and_rotation_follow_the_other_tabs(self) -> None:
        root, viewer = _split_viewer()
        viewer.wait_idle(root)
        viewer.fitted = False
        viewer.scale = 4.0
        viewer.offset = (0.4, 0.2)
        viewer._render()
        before = _view_fraction(viewer)
        viewer.notebook.select(2)
        viewer.wait_idle(root)
        on_plane = _ab_fraction(viewer)
        for index in (0, 2):
            self.assertAlmostEqual(before[index], on_plane[index], places=4)
        viewer._ab_zoom_at(30, 40, 2)
        zoomed = _ab_fraction(viewer)
        viewer.notebook.select(0)
        viewer.wait_idle(root)
        back = _view_fraction(viewer)
        for index in (0, 2):
            self.assertAlmostEqual(zoomed[index], back[index], places=4)
        viewer.notebook.select(2)
        viewer.wait_idle(root)
        viewer._zoom_fit_key()
        self.assertTrue(viewer.fitted)
        viewer._rotate()
        self.assertEqual(viewer.turns, 1)
        self.assertTrue(viewer.fitted)
        viewer.notebook.select(0)
        self.assertEqual(viewer.turns, 1)
        self.assertTrue(viewer.fitted)
        root.destroy()

    def test_next_dual_file_stays_on_ab_intensity(self) -> None:
        root, viewer = _split_viewer()
        viewer.wait_idle(root)
        viewer.notebook.select(2)
        viewer.wait_idle(root)
        viewer.ab_color.set("Green(R)")
        both = viewer.frame
        with (
            patch("cr3read.show.load_cr3", return_value=both),
            patch("cr3read.show.read_contents", return_value=()),
            patch("cr3read.show.read_metadata", return_value=()),
            patch("cr3read.show.has_dual_raw", return_value=True),
        ):
            viewer._load_path(IMAGES / "_38A5552.CR3")
            viewer.wait_idle(root)
        self.assertEqual(viewer.notebook.tab(viewer.notebook.select(), "text"), "A/B Intensity")
        self.assertEqual(viewer.ab_color.get(), "Green(R)")
        root.destroy()

    def test_next_file_without_dual_pixel_leaves_ab_intensity(self) -> None:
        root, viewer = _split_viewer()
        viewer.wait_idle(root)
        viewer.notebook.select(2)
        viewer.wait_idle(root)
        both = viewer.frame
        with (
            patch("cr3read.show.load_cr3", return_value=both),
            patch("cr3read.show.read_contents", return_value=()),
            patch("cr3read.show.read_metadata", return_value=()),
            patch("cr3read.show.has_dual_raw", return_value=False),
        ):
            viewer._load_path(IMAGES / "_38A5552.CR3")
            viewer.wait_idle(root)
        names = [viewer.notebook.tab(tab, "text") for tab in viewer.notebook.tabs()]
        self.assertNotIn("A/B Intensity", names)
        self.assertNotEqual(viewer.notebook.tab(viewer.notebook.select(), "text"), "A/B Intensity")
        root.destroy()


def _split_viewer():
    black = (100, 100, 100, 100)
    half = RawFrame(
        np.full((4, 4), 300, dtype=np.uint16),
        "RGGB",
        "RGBG",
        black,
        1100,
        (1.0, 1.0, 1.0, 1.0),
    )
    both = RawFrame(
        np.full((4, 4), 500, dtype=np.uint16),
        "RGGB",
        "RGBG",
        black,
        1100,
        (1.0, 1.0, 1.0, 1.0),
    )
    root = tk.Tk()
    with patch("cr3read.show.has_dual_raw", return_value=True):
        viewer = _Viewer(root, IMAGES / "_38A5551.CR3", both, (), None, None)
    viewer.frame = both
    viewer.dual_frame = half
    return root, viewer


if __name__ == "__main__":
    unittest.main()
