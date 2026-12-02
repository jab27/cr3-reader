"""Show one picture from a CR3 file at a time."""

from __future__ import annotations

import io
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
import tkinter.ttk as ttk
from PIL import Image, ImageTk

from cr3read.color import (
    SPACES,
    camera_histograms,
    camera_linear,
    camera_to_xyz_matrix,
    clip_mask,
    display_codes,
    encode_display,
    format_position,
    format_readout,
    linear_colorspace,
    paint_clip,
    pixel_bounds,
    raw_collage,
)
from cr3read.container import ContentItem, format_contents, read_contents
from cr3read.info import format_frame, read_metadata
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
        self.info_window = None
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
        tk.Button(tools, text="Information", command=self._open_info).pack(side=tk.LEFT, padx=4)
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
        status = tk.Frame(self.root)
        status.pack(fill=tk.X, padx=8, pady=(0, 6))
        status.columnconfigure(0, weight=1, uniform="status")
        status.columnconfigure(1, weight=1, uniform="status")
        status.columnconfigure(2, weight=1, uniform="status")
        self.place_label = tk.Label(status, anchor="w")
        self.place_label.grid(row=0, column=0, sticky="ew")
        self.color_label = tk.Label(status, anchor="center")
        self.color_label.grid(row=0, column=1, sticky="ew")
        tk.Label(status).grid(row=0, column=2, sticky="ew")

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
        self._set_readout("", "")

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
        self._refresh_info()
        self._set_readout("", "")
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
        self._refresh_histogram()

    def _update_buttons(self) -> None:
        key = self.views[self.index].key
        self.gamma_button.config(state=tk.NORMAL if key == "raw" else tk.DISABLED)
        color_state = tk.NORMAL if key == "camera" else tk.DISABLED
        for button in self.space_buttons:
            button.config(state=color_state)
        self.clip_button.config(state=color_state)
        self.histogram_button.config(state=tk.NORMAL if key == "camera" else tk.DISABLED)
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
        self._set_readout(*self._pixel_text(image_x, image_y))

    def _clear_selection(self, _event=None) -> None:
        self.selection = None
        self._region_text = None
        self._render()
        self._set_readout("", "")
        self._refresh_histogram()

    def _set_readout(self, place: str, colors: str) -> None:
        self.place_label.config(text=place)
        self.color_label.config(text=colors)

    def _show_readout(self) -> None:
        if self.selection is None:
            return
        if self._region_text is None:
            self._region_text = self._region_readout()
        self._set_readout(*self._region_text)

    def _pixel_text(self, x: float, y: float) -> tuple[str, str]:
        ix = int(np.floor(x))
        iy = int(np.floor(y))
        height, width = self.display.shape[:2]
        if ix < 0 or iy < 0 or ix >= width or iy >= height:
            return "", ""
        kind = self.views[self.index].key
        if kind == "camera":
            rgb = linear_colorspace(
                self.camera_linear[iy, ix].astype(np.float64),
                self.cam_to_xyz,
                self.space_var.get(),
            )
            return format_readout("camera", (ix, iy), rgb, space=self.space_var.get())
        if kind == "raw":
            return format_readout("raw", (ix, iy), self.display[iy, ix], float(self.sensor[iy, ix]))
        return format_readout("jpeg", (ix, iy), self.display[iy, ix])

    def _region_readout(self) -> tuple[str, str]:
        height, width = self.display.shape[:2]
        bounds = pixel_bounds(self.selection, height, width)
        if bounds is None:
            return "", ""
        x0, y0, x1, y1 = bounds
        kind = self.views[self.index].key
        if kind == "camera":
            linear = linear_colorspace(
                self.camera_linear[y0:y1, x0:x1],
                self.cam_to_xyz,
                self.space_var.get(),
            )
            rgb = np.asarray(linear, dtype=np.float64).reshape(-1, 3).mean(axis=0)
            return format_readout("camera", bounds, rgb, space=self.space_var.get())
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
        if self.views[self.index].key != "camera" or self.camera_linear is None:
            return ()
        image = self.camera_linear
        if self.selection is not None:
            bounds = pixel_bounds(self.selection, image.shape[0], image.shape[1])
            if bounds is None:
                image = image[0:0]
            else:
                x0, y0, x1, y1 = bounds
                image = image[y0:y1, x0:x1]
        space = self.space_var.get()
        linear = linear_colorspace(image, self.cam_to_xyz, space)
        return camera_histograms(display_codes(linear, space))

    def selection_label(self) -> str:
        if self.selection is None:
            return "Hele billedet"
        height, width = self.display.shape[:2]
        bounds = pixel_bounds(self.selection, height, width)
        if bounds is None:
            return "Hele billedet"
        return format_position(bounds)

    def _open_histogram(self) -> None:
        if self.views[self.index].key != "camera":
            return
        if self.histogram_window is not None:
            self.histogram_window.top.lift()
            self.histogram_window.refresh()
            return
        self.histogram_window = _HistogramWindow(self)

    def _refresh_histogram(self) -> None:
        if self.histogram_window is not None:
            self.histogram_window.refresh()

    def _open_info(self) -> None:
        if self.info_window is not None:
            self.info_window.top.lift()
            self.info_window.refresh()
            return
        self.info_window = _InfoWindow(self)

    def _refresh_info(self) -> None:
        if self.info_window is not None:
            self.info_window.refresh()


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
            tk.Label(self.body, text="Histogram findes kun for billedet fra råfilen.").pack(padx=8, pady=8)
            return
        for title, counts in charts:
            tk.Label(self.body, text=title, anchor="w").pack(fill=tk.X, padx=8)
            canvas = tk.Canvas(self.body, width=520, height=110, bg="white", highlightthickness=0)
            canvas.pack(padx=8, pady=(0, 8))
            _draw_bars(canvas, counts, _bar_color(title))

    def close(self) -> None:
        self.top.destroy()
        self.viewer.histogram_window = None


class _InfoWindow:
    def __init__(self, viewer: _Viewer) -> None:
        self.viewer = viewer
        self.top = tk.Toplevel(viewer.root)
        self.top.protocol("WM_DELETE_WINDOW", self.close)
        notebook = ttk.Notebook(self.top)
        notebook.pack(fill=tk.BOTH, expand=True)
        self.file_text = _scroll_text(notebook)
        self.raw_text = _scroll_text(notebook)
        notebook.add(self.file_text.master, text="Filindhold")
        notebook.add(self.raw_text.master, text="Råbillede")
        meta = tk.Frame(notebook)
        columns = ("identifier", "description", "value")
        self.table = ttk.Treeview(meta, columns=columns, show="headings")
        self.table.heading("identifier", text="Identifikator")
        self.table.heading("description", text="Beskrivelse")
        self.table.heading("value", text="Værdi")
        self.table.column("identifier", width=160, stretch=False)
        self.table.column("description", width=220, stretch=False)
        self.table.column("value", width=360, stretch=True)
        scroll = ttk.Scrollbar(meta, orient=tk.VERTICAL, command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        notebook.add(meta, text="Metadata")
        self.top.geometry("780x480")
        self.refresh()

    def refresh(self) -> None:
        self.top.title(self.viewer.path.name)
        _set_text(self.file_text, format_contents(self.viewer.contents))
        _set_text(self.raw_text, format_frame(self.viewer.frame))
        self.table.delete(*self.table.get_children())
        for index, row in enumerate(read_metadata(self.viewer.path)):
            self.table.insert(
                "",
                tk.END,
                iid=str(index),
                values=(row.identifier, row.description, row.value),
            )

    def close(self) -> None:
        self.top.destroy()
        self.viewer.info_window = None


def _scroll_text(notebook: ttk.Notebook) -> tk.Text:
    frame = tk.Frame(notebook)
    text = tk.Text(frame, wrap=tk.NONE, font="TkFixedFont")
    scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=text.yview)
    text.configure(yscrollcommand=scroll.set)
    text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scroll.pack(side=tk.RIGHT, fill=tk.Y)
    return text


def _set_text(widget: tk.Text, value: str) -> None:
    widget.configure(state=tk.NORMAL)
    widget.delete("1.0", tk.END)
    widget.insert("1.0", value)
    widget.configure(state=tk.DISABLED)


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
