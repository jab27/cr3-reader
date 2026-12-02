"""Show one picture from a CR3 file at a time."""

from __future__ import annotations

import io
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk

from cr3read.color import (
    SPACES,
    camera_histograms,
    camera_linear,
    camera_to_xyz_matrix,
    clip_mask,
    encode_display,
    format_readout,
    linear_colorspace,
    paint_clip,
    pixel_bounds,
    raw_collage,
    raw_histograms,
)
from cr3read.container import ContentItem, read_contents
from cr3read.load import RawFrame, load_cr3
from cr3read.views import ImageView, image_views

_CANVAS = (960, 640)
_ZOOM_MIN = 0.02
_ZOOM_MAX = 32.0
_WHEEL = 1.1


def ask_cr3_path(parent: tk.Misc | None = None) -> str | None:
    """Open a CR3 file dialog. Cancel returns None."""
    owns_root = parent is None
    if owns_root:
        parent = tk.Tk()
        parent.withdraw()
    try:
        chosen = filedialog.askopenfilename(
            parent=parent,
            title="Åbn CR3",
            filetypes=[("Canon CR3", "*.cr3"), ("Alle filer", "*.*")],
        )
    finally:
        if owns_root:
            parent.destroy()
    return chosen or None


def show_images(
    path: str | Path,
    frame: RawFrame,
    contents: tuple[ContentItem, ...],
    pick_path=None,
    on_loaded=None,
) -> None:
    """Open the viewer. ``pick_path`` replaces the file dialog when tests supply one."""
    root = tk.Tk()
    _Viewer(root, Path(path), frame, contents, pick_path, on_loaded)
    root.mainloop()


class _Viewer:
    def __init__(self, root, path, frame, contents, pick_path, on_loaded):
        self.root = root
        self.path = Path(path)
        self.frame = frame
        self.contents = contents
        self.pick_path = pick_path
        self.on_loaded = on_loaded
        self.views = image_views(contents)
        self.index = 0
        self.display = np.zeros((1, 1, 3), dtype=np.uint8)
        self.sensor = None
        self.camera_linear = None
        self.cam_to_xyz = None
        self._jpegs: dict[int, np.ndarray] = {}
        self.scale = 1.0
        self.offset = (0.0, 0.0)
        self.fitted = True
        self.selection = None
        self._region_text = None
        self._drag = None
        self._shift_down = False
        self.photo = None
        self.histogram_window = None
        self.root.title(self.path.name)
        self._build()
        self._show_current()

    def _build(self) -> None:
        top = tk.Frame(self.root)
        top.pack(side=tk.TOP, fill=tk.X)
        tk.Button(top, text="Åbn", command=self._open).pack(side=tk.LEFT, padx=4, pady=4)
        self.view_bar = tk.Frame(top)
        self.view_bar.pack(side=tk.LEFT, fill=tk.X)
        self.view_buttons: list[tk.Button] = []

        tools = tk.Frame(self.root)
        tools.pack(side=tk.TOP, fill=tk.X)
        self.gamma_var = tk.BooleanVar(value=False)
        self.gamma_button = tk.Checkbutton(
            tools, text="Gamma 2,2", variable=self.gamma_var, command=self._toggle_gamma
        )
        self.gamma_button.pack(side=tk.LEFT, padx=4)
        self.space_var = tk.StringVar(value=SPACES[0])
        self.space_buttons = []
        for space in SPACES:
            button = tk.Radiobutton(
                tools,
                text=space,
                variable=self.space_var,
                value=space,
                command=self._change_color,
            )
            button.pack(side=tk.LEFT, padx=2)
            self.space_buttons.append(button)
        self.clip_var = tk.BooleanVar(value=False)
        self.clip_button = tk.Checkbutton(
            tools, text="Vis klip", variable=self.clip_var, command=self._change_color
        )
        self.clip_button.pack(side=tk.LEFT, padx=4)
        self.histogram_button = tk.Button(tools, text="Histogram", command=self._open_histogram)
        self.histogram_button.pack(side=tk.LEFT, padx=4)
        tk.Button(tools, text="1:1", command=self._one_to_one).pack(side=tk.LEFT, padx=2)
        tk.Button(tools, text="Tilpas", command=self._fit).pack(side=tk.LEFT, padx=2)

        self.canvas = tk.Canvas(
            self.root,
            width=_CANVAS[0],
            height=_CANVAS[1],
            bg="#202020",
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.resolution = tk.Label(self.root, anchor="w")
        self.resolution.pack(fill=tk.X, padx=8)
        self.readout = tk.Label(self.root, anchor="w")
        self.readout.pack(fill=tk.X, padx=8, pady=(0, 6))

        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda event: self._wheel_step(event, _WHEEL))
        self.canvas.bind("<Button-5>", lambda event: self._wheel_step(event, 1 / _WHEEL))
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._motion)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<Motion>", self._hover)
        self.canvas.bind("<Configure>", self._configure)
        self.root.bind("<Escape>", self._clear_selection)
        self.root.bind("<KeyPress-Shift_L>", lambda _event: self._set_shift(True))
        self.root.bind("<KeyPress-Shift_R>", lambda _event: self._set_shift(True))
        self.root.bind("<KeyRelease-Shift_L>", lambda _event: self._set_shift(False))
        self.root.bind("<KeyRelease-Shift_R>", lambda _event: self._set_shift(False))
        self._rebuild_view_buttons()

    def _show_current(self) -> None:
        self._refresh_display()
        self._fit()
        self._update_buttons()

    def _rebuild_view_buttons(self) -> None:
        for child in self.view_bar.winfo_children():
            child.destroy()
        self.view_buttons = []
        for index, view in enumerate(self.views):
            button = tk.Button(
                self.view_bar, text=view.label, command=lambda i=index: self._select(i)
            )
            button.pack(side=tk.LEFT, padx=2, pady=4)
            self.view_buttons.append(button)

    def _select(self, index: int) -> None:
        self.index = index
        self.selection = None
        self._region_text = None
        self.fitted = True
        self._show_current()
        self._refresh_histogram()
        self.readout.config(text="")

    def _open(self) -> None:
        if self.pick_path is not None:
            chosen = self.pick_path()
        else:
            chosen = ask_cr3_path(self.root)
        if not chosen:
            return
        self._load_path(chosen)

    def _load_path(self, path) -> None:
        try:
            frame = load_cr3(path)
            contents = read_contents(path)
        except Exception as exc:
            messagebox.showerror("CR3", str(exc), parent=self.root)
            return
        previous = self.views[self.index]
        self.path = Path(path)
        self.frame = frame
        self.contents = contents
        self.views = image_views(contents)
        self.camera_linear = None
        self.cam_to_xyz = None
        self._jpegs = {}
        self.selection = None
        self._region_text = None
        self.index = _matching_index(self.views, previous, self.index)
        self.root.title(self.path.name)
        self._rebuild_view_buttons()
        self.fitted = True
        self._show_current()
        self._refresh_histogram()
        self.readout.config(text="")
        if self.on_loaded is not None:
            self.on_loaded(self.path, self.frame, self.contents)

    def _refresh_display(self) -> None:
        view = self.views[self.index]
        if view.key == "raw":
            self.display, self.sensor = raw_collage(self.frame, self.gamma_var.get())
            return
        self.sensor = None
        if view.key == "camera":
            if self.camera_linear is None:
                self.camera_linear = camera_linear(self.frame)
                self.cam_to_xyz = camera_to_xyz_matrix(self.frame.rgb_xyz_matrix)
            linear = linear_colorspace(self.camera_linear, self.cam_to_xyz, self.space_var.get())
            display = encode_display(linear, self.space_var.get())
            if self.clip_var.get():
                display = paint_clip(display, clip_mask(linear))
            self.display = np.ascontiguousarray(display)
            return
        self.display = self._jpeg_array(view)

    def _jpeg_array(self, view: ImageView) -> np.ndarray:
        key = id(view.jpeg)
        cached = self._jpegs.get(key)
        if cached is None:
            image = Image.open(io.BytesIO(view.jpeg)).convert("RGB")
            cached = np.asarray(image, dtype=np.uint8)
            self._jpegs[key] = cached
        return cached

    def _toggle_gamma(self) -> None:
        if self.views[self.index].key != "raw":
            return
        self._region_text = None
        self._refresh_display()
        self._render()
        self._show_readout()

    def _change_color(self) -> None:
        if self.views[self.index].key != "camera":
            return
        self._region_text = None
        self._refresh_display()
        self._render()
        self._show_readout()

    def _update_buttons(self) -> None:
        key = self.views[self.index].key
        self.gamma_button.config(state=tk.NORMAL if key == "raw" else tk.DISABLED)
        color_state = tk.NORMAL if key == "camera" else tk.DISABLED
        for button in self.space_buttons:
            button.config(state=color_state)
        self.clip_button.config(state=color_state)
        self.histogram_button.config(state=tk.NORMAL if key in ("raw", "camera") else tk.DISABLED)
        for index, button in enumerate(self.view_buttons):
            button.config(relief=tk.SUNKEN if index == self.index else tk.RAISED)
        view = self.views[self.index]
        if view.key == "jpeg" and view.width is not None:
            self.resolution.config(text=f"{view.width} x {view.height}")
        else:
            height, width = self.display.shape[:2]
            self.resolution.config(text=f"{width} x {height}")

    def _canvas_size(self) -> tuple[int, int]:
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width <= 1 or height <= 1:
            return _CANVAS
        return width, height

    def _configure(self, _event) -> None:
        if self.fitted:
            self._fit()
        else:
            self._render()

    def _fit(self) -> None:
        width, height = self._canvas_size()
        image_height, image_width = self.display.shape[:2]
        self.scale = min(width / image_width, height / image_height)
        self.offset = (
            (image_width - width / self.scale) / 2,
            (image_height - height / self.scale) / 2,
        )
        self.fitted = True
        self._render()

    def _one_to_one(self) -> None:
        self._zoom_to(1.0)

    def _zoom_to(self, scale: float) -> None:
        width, height = self._canvas_size()
        center = self._to_image(width / 2, height / 2)
        self.scale = scale
        self.offset = (center[0] - width / 2 / self.scale, center[1] - height / 2 / self.scale)
        self.fitted = False
        self._render()

    def _wheel(self, event) -> None:
        self._wheel_step(event, _WHEEL if event.delta > 0 else 1 / _WHEEL)

    def _wheel_step(self, event, factor: float) -> None:
        image_x, image_y = self._to_image(event.x, event.y)
        proposed = self.scale * factor
        if factor > 1:
            proposed = min(proposed, max(_ZOOM_MAX, self.scale))
        else:
            proposed = max(proposed, _ZOOM_MIN)
        self.scale = proposed
        self.offset = (image_x - event.x / self.scale, image_y - event.y / self.scale)
        self.fitted = False
        self._render()

    def _to_image(self, x: float, y: float) -> tuple[float, float]:
        return self.offset[0] + x / self.scale, self.offset[1] + y / self.scale

    def _to_canvas(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.offset[0]) * self.scale, (y - self.offset[1]) * self.scale

    def _set_shift(self, down: bool) -> None:
        self._shift_down = down

    def _press(self, event) -> None:
        self._drag = {
            "x": event.x,
            "y": event.y,
            "shift": bool(event.state & 0x0001) or self._shift_down,
            "offset": self.offset,
            "image": self._to_image(event.x, event.y),
            "moved": False,
        }

    def _motion(self, event) -> None:
        drag = self._drag
        if drag is None:
            return
        if abs(event.x - drag["x"]) + abs(event.y - drag["y"]) > 3:
            drag["moved"] = True
        if drag["shift"]:
            self.selection = _normalize(drag["image"], self._to_image(event.x, event.y))
            self._region_text = None
            self._render()
            self._show_readout()
            return
        if drag["moved"]:
            dx = (event.x - drag["x"]) / self.scale
            dy = (event.y - drag["y"]) / self.scale
            origin_x, origin_y = drag["offset"]
            self.offset = (origin_x - dx, origin_y - dy)
            self.fitted = False
            self._render()

    def _release(self, event) -> None:
        drag = self._drag
        self._drag = None
        if drag is None:
            return
        if drag["shift"] and drag["moved"]:
            self.selection = _normalize(drag["image"], self._to_image(event.x, event.y))
            self._region_text = None
            self._render()
            self._show_readout()
            self._refresh_histogram()
        elif not drag["shift"] and not drag["moved"]:
            self._clear_selection()

    def _hover(self, event) -> None:
        if self.selection is not None or self._drag is not None:
            return
        image_x, image_y = self._to_image(event.x, event.y)
        self.readout.config(text=self._pixel_text(image_x, image_y))

    def _clear_selection(self, _event=None) -> None:
        self.selection = None
        self._region_text = None
        self._render()
        self.readout.config(text="")
        self._refresh_histogram()

    def _show_readout(self) -> None:
        if self.selection is None:
            return
        if self._region_text is None:
            self._region_text = self._region_readout()
        self.readout.config(text=self._region_text)

    def _pixel_text(self, x: float, y: float) -> str:
        ix = int(np.floor(x))
        iy = int(np.floor(y))
        height, width = self.display.shape[:2]
        if ix < 0 or iy < 0 or ix >= width or iy >= height:
            return ""
        kind = self.views[self.index].key
        if kind == "camera":
            rgb = linear_colorspace(
                self.camera_linear[iy, ix].astype(np.float64),
                self.cam_to_xyz,
                self.space_var.get(),
            )
            return format_readout("camera", (ix, iy), rgb)
        if kind == "raw":
            return format_readout("raw", (ix, iy), self.display[iy, ix], float(self.sensor[iy, ix]))
        return format_readout("jpeg", (ix, iy), self.display[iy, ix])

    def _region_readout(self) -> str:
        height, width = self.display.shape[:2]
        bounds = pixel_bounds(self.selection, height, width)
        if bounds is None:
            return ""
        x0, y0, x1, y1 = bounds
        kind = self.views[self.index].key
        if kind == "camera":
            linear = linear_colorspace(
                self.camera_linear[y0:y1, x0:x1],
                self.cam_to_xyz,
                self.space_var.get(),
            )
            rgb = np.asarray(linear, dtype=np.float64).reshape(-1, 3).mean(axis=0)
            return format_readout("camera", bounds, rgb)
        rgb = self.display[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
        sensor = float(self.sensor[y0:y1, x0:x1].mean()) if kind == "raw" else None
        return format_readout(kind, bounds, rgb, sensor)

    def _render(self) -> None:
        width, height = self._canvas_size()
        self.photo = ImageTk.PhotoImage(Image.fromarray(self._viewport(width, height)))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
        if self.selection is None:
            return
        x0, y0 = self._to_canvas(self.selection[0], self.selection[1])
        x1, y1 = self._to_canvas(self.selection[2], self.selection[3])
        self.canvas.create_rectangle(x0, y0, x1, y1, outline="#ffdd33", width=2)

    def _viewport(self, width: int, height: int) -> np.ndarray:
        canvas = np.full((height, width, 3), 32, dtype=np.uint8)
        image_height, image_width = self.display.shape[:2]
        x0, y0 = self.offset
        x1 = x0 + width / self.scale
        y1 = y0 + height / self.scale
        left = max(0, int(np.floor(x0)))
        top = max(0, int(np.floor(y0)))
        right = min(image_width, int(np.ceil(x1)))
        bottom = min(image_height, int(np.ceil(y1)))
        if left >= right or top >= bottom:
            return canvas
        crop = np.ascontiguousarray(self.display[top:bottom, left:right])
        out_w = max(1, int(round((min(x1, image_width) - max(x0, 0)) * self.scale)))
        out_h = max(1, int(round((min(y1, image_height) - max(y0, 0)) * self.scale)))
        out_w = min(out_w, width)
        out_h = min(out_h, height)
        resized = np.asarray(
            Image.fromarray(crop).resize((out_w, out_h), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
        screen_x = max(0, int(round((max(x0, 0) - x0) * self.scale)))
        screen_y = max(0, int(round((max(y0, 0) - y0) * self.scale)))
        copy_h = min(resized.shape[0], height - screen_y)
        copy_w = min(resized.shape[1], width - screen_x)
        if copy_h > 0 and copy_w > 0:
            canvas[screen_y : screen_y + copy_h, screen_x : screen_x + copy_w] = resized[
                :copy_h, :copy_w
            ]
        return canvas

    def current_histograms(self):
        key = self.views[self.index].key
        if key == "raw":
            return raw_histograms(self.frame, self.selection)
        if key == "camera":
            return camera_histograms(self.frame, self.selection)
        return ()

    def selection_label(self) -> str:
        if self.selection is None:
            return "Hele billedet"
        height, width = self.display.shape[:2]
        bounds = pixel_bounds(self.selection, height, width)
        if bounds is None:
            return "Hele billedet"
        x0, y0, x1, y1 = bounds
        return f"{x0}, {y0} – {x1}, {y1}"

    def _open_histogram(self) -> None:
        if self.views[self.index].key not in ("raw", "camera"):
            return
        if self.histogram_window is not None:
            self.histogram_window.top.lift()
            self.histogram_window.refresh()
            return
        self.histogram_window = _HistogramWindow(self)

    def _refresh_histogram(self) -> None:
        if self.histogram_window is not None:
            self.histogram_window.refresh()


class _HistogramWindow:
    def __init__(self, viewer: _Viewer) -> None:
        self.viewer = viewer
        self.top = tk.Toplevel(viewer.root)
        self.top.title("Histogram")
        self.top.protocol("WM_DELETE_WINDOW", self.close)
        bar = tk.Frame(self.top)
        bar.pack(fill=tk.X)
        tk.Button(bar, text="Hele billedet", command=viewer._clear_selection).pack(
            side=tk.LEFT, padx=4, pady=4
        )
        self.status = tk.Label(bar, anchor="w")
        self.status.pack(side=tk.LEFT, padx=8)
        self.body = tk.Frame(self.top)
        self.body.pack(fill=tk.BOTH, expand=True)
        self.refresh()

    def refresh(self) -> None:
        for child in self.body.winfo_children():
            child.destroy()
        charts = self.viewer.current_histograms()
        self.status.config(text=self.viewer.selection_label())
        if not charts:
            tk.Label(self.body, text="Histogram findes kun for råbilledet.").pack(padx=8, pady=8)
            return
        for title, counts in charts:
            tk.Label(self.body, text=title, anchor="w").pack(fill=tk.X, padx=8)
            canvas = tk.Canvas(self.body, width=520, height=110, bg="white", highlightthickness=0)
            canvas.pack(padx=8, pady=(0, 8))
            _draw_bars(canvas, counts, _bar_color(title))

    def close(self) -> None:
        self.top.destroy()
        self.viewer.histogram_window = None


def _matching_index(views: tuple[ImageView, ...], previous: ImageView, index: int) -> int:
    for candidate, view in enumerate(views):
        if view.key == previous.key and view.label == previous.label:
            return candidate
    if index < len(views) and views[index].key == previous.key:
        return index
    return 0


def _normalize(start: tuple[float, float], end: tuple[float, float]):
    x0, y0 = start
    x1, y1 = end
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _bar_color(title: str) -> str:
    if title.startswith("Rød"):
        return "#c04040"
    if title.startswith("Blå"):
        return "#4060c0"
    if title == "Alle":
        return "#444444"
    return "#2e8b57"


def _draw_bars(canvas: tk.Canvas, counts: np.ndarray, color: str) -> None:
    peak = int(counts.max()) if counts.size else 1
    peak = max(peak, 1)
    for index, count in enumerate(counts):
        bar_height = int(float(count) / peak * 100)
        x = 4 + index * 2
        canvas.create_rectangle(x, 104 - bar_height, x + 2, 104, fill=color, width=0)
