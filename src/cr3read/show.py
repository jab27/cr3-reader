"""Show one picture from a CR3 file at a time."""

from __future__ import annotations

import io
import math
import queue
import string
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
import tkinter.ttk as ttk
from PIL import Image, ImageDraw, ImageTk

from cr3read.color import (
    DEMOSAIC,
    SPACES,
    camera_histograms,
    camera_linear,
    camera_to_xyz_matrix,
    clip_mask,
    demosaic_linear,
    display_codes,
    encode_display,
    format_position,
    format_readout,
    linear_colorspace,
    nearest_linear,
    plane_black,
    pixel_bounds,
    raw_collage,
    sensor_fraction,
)
from cr3read.container import ContentItem, format_contents, has_dual_raw, read_contents
from cr3read.dual import analyze, color_choices, gray_pair, plot_image, sample_triple, tint_gray
from cr3read.info import format_frame, metadata_cell, read_metadata
from cr3read.load import RawFrame, load_cr3
from cr3read.views import ImageView, image_views

_CANVAS = (960, 640)
_ZOOM_MIN = 0.02
_ZOOM_MAX = 32.0
_WHEEL = 1.1
_BG = "#1e1e1e"
_FG = "#e6e6e6"
_PANEL = "#2a2a2a"
_INFO_TABS = ("Contents", "Sensor", "Metadata", "Help")
_AB_TAB = "A/B Intensity"
_REVISION = "8 December 2026"
_HELP_TEXT = f"""Last change: {_REVISION}

Shortcuts
F5 — Reload the folder list and the open folders.
Escape — Cancel a load, or clear a selection.
Ctrl+0 — Fit the whole picture.
Ctrl+1 — Zoom to 100%.

Zoom
The mouse wheel zooms in and out around the pointer.

Selection
Hold Shift and drag to select an area.

RGB
The numbers at the bottom are the color under the pointer. For a selection they are the average of that area.

A/B Intensity
On a dual pixel file this tab follows Bayer A. Bayer A is on the left of the line. The right side is Bayer A+B or Calculated Bayer B. The wheel zooms and a drag moves the picture, and the turn icon rotates it with the other pictures. The plots use the visible area of the chosen color. A is across and the right-hand layer is up, with lines at 1:1, 2:1, and 1:2. Under the picture, X x Y is the mosaic pixel and the sensor lines show AB, A, and the chosen layer.
"""
_ZOOM_CHOICES = ("10 %", "25 %", "50 %", "100 %", "Fit")
_ZOOM_SCALE = {"10 %": 0.10, "25 %": 0.25, "50 %": 0.50, "100 %": 1.0}


def _rotate_icon(master: tk.Misc, dim: bool = False) -> ImageTk.PhotoImage:
    """Clockwise arrow on a 50 percent dark disc. Dim when no picture is shown."""
    size = 28
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    plate = 64 if dim else 128
    ink = 90 if dim else 255
    draw.ellipse((0, 0, size - 1, size - 1), fill=(0x1E, 0x1E, 0x1E, plate))
    color = (0xE6, 0xE6, 0xE6, ink)
    center = (size - 1) / 2
    radius = size * 0.30
    box = (center - radius, center - radius, center + radius, center + radius)
    draw.arc(box, start=20, end=300, fill=color, width=2)
    angle = math.radians(300)
    end_x = center + radius * math.cos(angle)
    end_y = center + radius * math.sin(angle)
    tangent_x, tangent_y = -math.sin(angle), math.cos(angle)
    normal_x, normal_y = -tangent_y, tangent_x
    tip = (end_x + tangent_x * 7, end_y + tangent_y * 7)
    side_a = (end_x + normal_x * 4.5, end_y + normal_y * 4.5)
    side_b = (end_x - normal_x * 4.5, end_y - normal_y * 4.5)
    draw.polygon([tip, side_a, side_b], fill=color)
    return ImageTk.PhotoImage(image, master=master)


def _claim_windows_taskbar() -> None:
    """Let the window icon replace Python's icon on the Windows taskbar."""
    import sys

    if sys.platform != "win32":
        return
    import ctypes

    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("jab27.cr3read")


def _install_window_icon(root: tk.Misc) -> None:
    """Bayer tile for the title bar and the taskbar."""
    photos = []
    cells = (
        (192, 48, 48),
        (46, 139, 87),
        (46, 139, 87),
        (64, 96, 192),
    )
    for size in (16, 32, 48):
        image = Image.new("RGB", (size, size), (0x1E, 0x1E, 0x1E))
        draw = ImageDraw.Draw(image)
        half = size // 2
        boxes = (
            (0, 0, half, half),
            (half, 0, size, half),
            (0, half, half, size),
            (half, half, size, size),
        )
        for box, color in zip(boxes, cells, strict=True):
            draw.rectangle(box, fill=color)
        photos.append(ImageTk.PhotoImage(image, master=root))
    root.iconphoto(True, *photos)
    root._bayer_icons = photos


def _quadrant(x: int, y: int, height: int, width: int) -> int:
    """Bayer collage corner: 0 top-left, then across, then the bottom row."""
    column = 0 if x < width // 2 else 1
    row = 0 if y < height // 2 else 1
    return row * 2 + column


def clockwise(image: np.ndarray | None, turns: int):
    """Rotate an array clockwise by ``turns`` quarter-turns."""
    if image is None or turns % 4 == 0:
        return image
    return np.rot90(image, -turns)


def rotate_tiles(image: np.ndarray | None, turns: int):
    """Rotate each quadrant of a 2×2 grid clockwise, keeping its corner."""
    if image is None or turns % 4 == 0:
        return image
    height, width = image.shape[:2]
    tile_h, tile_w = height // 2, width // 2
    sample = clockwise(image[:tile_h, :tile_w], turns)
    new_h, new_w = sample.shape[:2]
    out = np.empty((new_h * 2, new_w * 2) + image.shape[2:], dtype=image.dtype)
    for row in (0, 1):
        for col in (0, 1):
            tile = image[row * tile_h : (row + 1) * tile_h, col * tile_w : (col + 1) * tile_w]
            out[row * new_h : (row + 1) * new_h, col * new_w : (col + 1) * new_w] = clockwise(tile, turns)
    return out


def _apply_dark(root: tk.Misc) -> None:
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=_BG, foreground=_FG, fieldbackground=_PANEL)
    style.configure("TFrame", background=_BG)
    style.configure("TLabel", background=_BG, foreground=_FG)
    style.configure("Spinner.TFrame", background=_PANEL)
    style.configure("Spinner.TLabel", background=_PANEL, foreground=_FG)
    style.configure("TButton", background=_PANEL, foreground=_FG, padding=(8, 3))
    style.configure("TCheckbutton", background=_BG, foreground=_FG)
    style.configure("TRadiobutton", background=_BG, foreground=_FG)
    style.configure("TNotebook", background=_BG, borderwidth=0)
    style.configure("TNotebook.Tab", background=_PANEL, foreground=_FG, padding=(12, 5))
    style.map(
        "TNotebook.Tab",
        background=[("selected", "#3a3a3a")],
        foreground=[("selected", "#ffffff")],
    )
    style.map("TButton", background=[("disabled", "#262626"), ("active", "#3a3a3a")])
    style.map("TCheckbutton", background=[("disabled", _BG), ("active", _BG)])
    style.map("TRadiobutton", background=[("disabled", _BG), ("active", _BG)])
    style.configure(
        "Treeview",
        background="#252525",
        foreground=_FG,
        fieldbackground="#252525",
        borderwidth=0,
    )
    style.configure("Treeview.Heading", background=_PANEL, foreground=_FG)
    style.map("Treeview", background=[("selected", "#3a3a3a")], foreground=[("selected", "#ffffff")])
    style.configure("TCombobox", fieldbackground=_PANEL, background=_PANEL, foreground=_FG)
    style.map("TCombobox", fieldbackground=[("readonly", _PANEL)], foreground=[("readonly", _FG)])
    root.configure(bg=_BG)
    _install_window_icon(root)


def ask_cr3_path(parent: tk.Misc | None = None) -> str | None:
    """Open a CR3 file dialog. Cancel returns None."""
    owns_root = parent is None
    if owns_root:
        parent = tk.Tk()
        parent.withdraw()
    try:
        chosen = filedialog.askopenfilename(
            parent=parent,
            title="Open CR3",
            filetypes=[("Canon CR3", "*.cr3"), ("All files", "*.*")],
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
    """Open the viewer on one file."""
    _claim_windows_taskbar()
    root = tk.Tk()
    _Viewer(root, Path(path), frame, contents, pick_path, on_loaded)
    root.mainloop()


def show_browser(on_loaded=None) -> None:
    """Open the viewer with the file list and no picture yet."""
    _claim_windows_taskbar()
    root = tk.Tk()
    _Viewer(root, None, None, (), None, on_loaded)
    root.mainloop()


class _Viewer:
    def __init__(self, root, path, frame, contents, pick_path, on_loaded):
        self.root = root
        self.path = Path(path) if path is not None else None
        self.frame = frame
        self.dual_frame = None
        self.dual_linear = None
        self._ab_gray_a = None
        self._ab_gray_ab = None
        self._ab_gray_b = None
        self._ab_photo = None
        self._ab_plot_photo = None
        self._ab_wipe = 0.5
        self._ab_drag = None
        self._ab_after = None
        self._ab_serial = 0
        self._ab_last_rect = None
        self._ab_shown_index = 0
        self._ab_sensor_rows: tuple = ()
        self._ab_pointer_at: tuple[float, float] | None = None
        self._dual_demo_cache: dict[str, np.ndarray] = {}
        self.contents = contents
        self.pick_path = pick_path
        self.on_loaded = on_loaded
        self.folder = (self.path.parent if self.path is not None else Path.cwd()).resolve()
        self.dual = bool(self.path is not None and self.path.is_file() and has_dual_raw(self.path))
        self.views = image_views(contents, self.dual)
        self.index = 0
        self.display = np.zeros((1, 1, 3), dtype=np.uint8)
        self.sensor = None
        self.camera_linear = None
        self.cam_to_xyz = None
        self._demo_cache: dict[str, np.ndarray] = {}
        self._jpegs: dict[int, np.ndarray] = {}
        self._file_entries: list[Path] = []
        self._filling = False
        self.scale = 1.0
        self.offset = (0.0, 0.0)
        self.fitted = True
        self._anchor = None
        self._placement_plane = False
        self._hold_anchor = False
        self._sensor_mark = (None, None)
        self.selection = None
        self._region_text = None
        self._drag = None
        self._shift_down = False
        self.turns = 0
        self._building_tabs = False
        self._base_mask = None
        self.clip_mask = None
        self._charts = ()
        self._busy = False
        self._workers = 0
        self._polling = False
        self._done_queue = queue.Queue()
        self._inside_finish = False
        self._pending = None
        self._cancel_event = None
        self._job_serial = 0
        self._spin_step = 0
        self._spin_after = None
        self._poll_after = None
        self._metadata_rows = None
        self._metadata_error = None
        self.display = None
        self.sensor = None
        self.photo = None
        self.histogram_window = None
        self.root.title(self._window_title())
        self._build()
        self._show_current()

    def _build(self) -> None:
        _apply_dark(self.root)
        side = ttk.Frame(self.root)
        side.pack(side=tk.LEFT, fill=tk.Y)
        self.folder_tree = ttk.Treeview(side, show="tree", selectmode="browse")
        self.folder_tree.pack(fill=tk.BOTH, expand=True, padx=6, pady=(6, 0))
        self.folder_tree.bind("<<TreeviewOpen>>", self._open_folder_node)
        self.folder_tree.bind("<<TreeviewSelect>>", self._choose_folder)
        self.folder_tree.bind("<F5>", self._refresh_lists)
        self.file_list = tk.Listbox(
            side,
            bg="#252525",
            fg=_FG,
            selectbackground="#3a3a3a",
            selectforeground="#ffffff",
            highlightthickness=0,
            borderwidth=0,
            activestyle="none",
        )
        self.file_list.pack(fill=tk.BOTH, expand=True, padx=6, pady=(6, 0))
        self.file_list.bind("<<ListboxSelect>>", self._choose_entry)
        self.file_list.bind("<F5>", self._refresh_lists)
        self._seed_drives()
        hist = ttk.Frame(side)
        hist.pack(fill=tk.X, padx=6, pady=(0, 6))
        self.mini = tk.Canvas(hist, width=238, height=90, bg="#252525", highlightthickness=0)
        self.mini.pack(fill=tk.X)
        self.mini.bind("<Button-1>", lambda _event: self._open_histogram())
        self.expand_hist = tk.Button(
            hist,
            text="⤢",
            command=self._open_histogram,
            bg="#252525",
            fg=_FG,
            activebackground="#252525",
            activeforeground=_FG,
            relief=tk.FLAT,
            borderwidth=0,
            highlightthickness=0,
            padx=2,
            pady=0,
        )
        self.expand_hist.place(relx=1.0, x=-6, y=4, anchor="ne")
        self._fill_files(self.folder)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.picture = ttk.Frame(self.root)
        self.tool_row = ttk.Frame(self.picture)
        self.tool_row.pack(fill=tk.X, padx=4, pady=4)
        self.gamma_var = tk.BooleanVar(value=False)
        self.gamma_button = ttk.Checkbutton(
            self.tool_row, text="Gamma 2.2", variable=self.gamma_var, command=self._toggle_gamma
        )
        self.space_var = tk.StringVar(value=SPACES[0])
        self.space_combo = ttk.Combobox(
            self.tool_row, textvariable=self.space_var, values=SPACES, state="readonly", width=14
        )
        self.space_combo.bind("<<ComboboxSelected>>", lambda _event: self._change_color())
        self.demo_var = tk.StringVar(value=DEMOSAIC[0])
        self.demo_combo = ttk.Combobox(
            self.tool_row, textvariable=self.demo_var, values=DEMOSAIC, state="readonly", width=18
        )
        self.demo_combo.bind("<<ComboboxSelected>>", lambda _event: self._change_demo())
        self.clip_var = tk.BooleanVar(value=False)
        self.clip_button = ttk.Checkbutton(
            self.tool_row, text="Show clip", variable=self.clip_var, command=self._toggle_clip
        )
        self.canvas = tk.Canvas(
            self.picture,
            width=_CANVAS[0],
            height=_CANVAS[1],
            bg=_BG,
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.rotate_icon = _rotate_icon(self.root)
        self.rotate_icon_dim = _rotate_icon(self.root, dim=True)
        self._sensor_mark = (None, None)
        size_row = ttk.Frame(self.picture)
        size_row.pack(fill=tk.X, padx=8)
        size_row.columnconfigure(0, weight=1, uniform="size")
        size_row.columnconfigure(1, weight=1, uniform="size")
        size_row.columnconfigure(2, weight=1, uniform="size")
        self.resolution = ttk.Label(size_row, anchor="w")
        self.resolution.grid(row=0, column=0, sticky="ew")
        self.sensor_line = tk.Canvas(size_row, height=22, bg=_BG, highlightthickness=0)
        self.sensor_line.grid(row=0, column=1, sticky="ew")
        self.sensor_line.bind("<Configure>", self._redraw_sensor)
        ttk.Label(size_row).grid(row=0, column=2, sticky="ew")
        status = ttk.Frame(self.picture)
        status.pack(fill=tk.X, padx=8, pady=(0, 6))
        status.columnconfigure(0, weight=1, uniform="status")
        status.columnconfigure(1, weight=1, uniform="status")
        status.columnconfigure(2, weight=1, uniform="status")
        self.place_label = ttk.Label(status, anchor="w")
        self.place_label.grid(row=0, column=0, sticky="ew")
        self.color_label = ttk.Label(status, anchor="center")
        self.color_label.grid(row=0, column=1, sticky="ew")
        self.zoom_var = tk.StringVar(value="Fit")
        self.zoom_combo = ttk.Combobox(
            status,
            textvariable=self.zoom_var,
            values=_ZOOM_CHOICES,
            state="readonly",
            width=8,
        )
        self.zoom_combo.grid(row=0, column=2, sticky="e")
        self.zoom_combo.bind("<<ComboboxSelected>>", self._choose_zoom)

        self.file_text = _scroll_text(self.notebook)
        self.raw_text = _scroll_text(self.notebook)
        self.meta_frame = ttk.Frame(self.notebook)
        meta_bar = ttk.Frame(self.meta_frame)
        meta_bar.pack(side=tk.TOP, fill=tk.X, padx=6, pady=(6, 0))
        ttk.Label(meta_bar, text="Filter").pack(side=tk.LEFT)
        self.meta_filter = tk.StringVar()
        ttk.Entry(meta_bar, textvariable=self.meta_filter).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 0)
        )
        columns = ("identifier", "description", "value", "vis")
        self.meta_table = ttk.Treeview(self.meta_frame, columns=columns, show="headings")
        self.meta_table.heading("identifier", text="Identifier")
        self.meta_table.heading("description", text="Description")
        self.meta_table.heading("value", text="Value")
        self.meta_table.heading("vis", text="")
        self.meta_table.column("identifier", width=160, stretch=False)
        self.meta_table.column("description", width=240, stretch=False)
        self.meta_table.column("value", width=360, stretch=True)
        self.meta_table.column("vis", width=56, stretch=False, anchor="center")
        meta_scroll = ttk.Scrollbar(self.meta_frame, orient=tk.VERTICAL, command=self.meta_table.yview)
        self.meta_table.configure(yscrollcommand=meta_scroll.set)
        self.meta_table.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        meta_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.meta_table.bind("<ButtonRelease-1>", self._metadata_click)
        self.meta_filter.trace_add("write", lambda *_args: self._fill_metadata())
        self.metadata_window = None
        self.help_text = _scroll_text(self.notebook)
        self.help_text.configure(wrap=tk.WORD)
        _set_text(self.help_text, _HELP_TEXT)
        self.ab_frame = ttk.Frame(self.notebook)
        bar = ttk.Frame(self.ab_frame)
        bar.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(8, 0))
        ttk.Label(bar, text="Color").pack(side=tk.LEFT)
        self.ab_color = tk.StringVar(value=color_choices("RGGB")[0])
        self.ab_color_box = ttk.Combobox(
            bar, textvariable=self.ab_color, values=color_choices("RGGB"), state="readonly", width=14
        )
        self.ab_color_box.pack(side=tk.LEFT, padx=(6, 0))
        self.ab_color_box.bind("<<ComboboxSelected>>", self._ab_color_changed)
        ttk.Label(bar, text="Layer").pack(side=tk.LEFT, padx=(12, 0))
        self.ab_layer = tk.StringVar(value="B-calculated")
        self.ab_layer_box = ttk.Combobox(
            bar,
            textvariable=self.ab_layer,
            values=("AB-bayer", "B-calculated"),
            state="readonly",
            width=14,
        )
        self.ab_layer_box.pack(side=tk.LEFT, padx=(6, 0))
        self.ab_layer_box.bind("<<ComboboxSelected>>", self._ab_layer_changed)
        body = ttk.Frame(self.ab_frame)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        graphs = ttk.Frame(body)
        graphs.pack(side=tk.RIGHT, fill=tk.Y, padx=8, pady=8)
        self.ab_plot = tk.Canvas(graphs, width=320, height=360, bg="#252525", highlightthickness=0)
        self.ab_plot.pack(side=tk.TOP)
        self.ab_levels = tk.Canvas(graphs, width=320, height=120, bg="#252525", highlightthickness=0)
        self.ab_levels.pack(side=tk.TOP, pady=(8, 0))
        picture = ttk.Frame(body)
        picture.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.ab_canvas = tk.Canvas(picture, bg=_BG, highlightthickness=0)
        self.ab_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        readout = ttk.Frame(picture)
        readout.pack(side=tk.TOP, fill=tk.X, padx=8)
        readout.columnconfigure(0, weight=1, uniform="absize")
        readout.columnconfigure(1, weight=1, uniform="absize")
        readout.columnconfigure(2, weight=1, uniform="absize")
        self.ab_place = ttk.Label(readout, anchor="w")
        self.ab_place.grid(row=0, column=0, sticky="ew")
        self.ab_sensor_ab = tk.Canvas(readout, height=22, bg=_BG, highlightthickness=0)
        self.ab_sensor_a = tk.Canvas(readout, height=22, bg=_BG, highlightthickness=0)
        self.ab_sensor_b = tk.Canvas(readout, height=22, bg=_BG, highlightthickness=0)
        self.ab_sensor_ab.grid(row=0, column=1, sticky="ew")
        self.ab_sensor_a.grid(row=1, column=1, sticky="ew")
        self.ab_sensor_b.grid(row=2, column=1, sticky="ew")
        self.ab_zoom_combo = ttk.Combobox(
            readout,
            textvariable=self.zoom_var,
            values=_ZOOM_CHOICES,
            state="readonly",
            width=8,
        )
        self.ab_zoom_combo.grid(row=0, column=2, sticky="e")
        self.ab_zoom_combo.bind("<<ComboboxSelected>>", self._choose_zoom)
        for sensor in (self.ab_sensor_ab, self.ab_sensor_a, self.ab_sensor_b):
            sensor.bind("<Configure>", lambda _event: self._ab_draw_sensor_rows())
        self.ab_canvas.bind("<Configure>", self._ab_configured)
        self.ab_canvas.bind("<MouseWheel>", self._ab_wheel)
        self.ab_canvas.bind("<Button-4>", lambda event: self._ab_zoom_at(event.x, event.y, _WHEEL))
        self.ab_canvas.bind("<Button-5>", lambda event: self._ab_zoom_at(event.x, event.y, 1 / _WHEEL))
        self.ab_canvas.bind("<ButtonPress-1>", self._ab_press)
        self.ab_canvas.bind("<B1-Motion>", self._ab_motion)
        self.ab_canvas.bind("<ButtonRelease-1>", self._ab_release)
        self.ab_canvas.bind("<Motion>", self._ab_pointer)
        self.ab_canvas.bind("<Leave>", lambda _event: self._ab_clear_readout())
        self._image_frames: list[ttk.Frame] = []
        self._build_spinner(self.canvas)
        self._rebuild_tabs()

        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda event: self._wheel_step(event, _WHEEL))
        self.canvas.bind("<Button-5>", lambda event: self._wheel_step(event, 1 / _WHEEL))
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._motion)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<Motion>", self._hover)
        self.canvas.bind("<Configure>", self._configure)
        self.root.bind("<Escape>", self._escape)
        for sequence, handler in (
            ("<Control-0>", self._zoom_fit_key),
            ("<Control-Key-0>", self._zoom_fit_key),
            ("<Control-1>", self._zoom_100_key),
            ("<Control-Key-1>", self._zoom_100_key),
        ):
            self.root.bind(sequence, handler)
        self.root.bind("<KeyPress-Shift_L>", lambda _event: self._set_shift(True))
        self.root.bind("<KeyPress-Shift_R>", lambda _event: self._set_shift(True))
        self.root.bind("<KeyRelease-Shift_L>", lambda _event: self._set_shift(False))
        self.root.bind("<KeyRelease-Shift_R>", lambda _event: self._set_shift(False))
        self.notebook.bind("<<NotebookTabChanged>>", self._tab_changed)
        self.root.bind_all("<F5>", self._refresh_lists)
        self.root.bind("<Destroy>", self._forget_refresh, add="+")

    def _show_current(self) -> None:
        if self.frame is None:
            self._update_tools()
            self._draw_mini()
            return
        view = self.views[self.index]
        if view.key == "jpeg":
            self._cancel_current()
            self._refresh_display()
            self._present_display()
            return
        self._request_picture()

    def _present_display(self) -> None:
        if self.fitted:
            self._anchor = None
            self._fit()
        elif self._anchor is not None:
            self._restore_view()
        else:
            self._render()
        self._update_tools()
        self._request_histogram()

    def _begin_job(self, work, done, spinner: bool = True) -> None:
        if self._inside_finish:
            self._pending = (work, done, spinner)
            return
        if self._busy:
            if self._cancel_event is not None:
                self._cancel_event.set()
            self._pending = (work, done, spinner)
            return
        self._launch(work, done, spinner)

    def _launch(self, work, done, spinner: bool = True) -> None:
        self._job_serial += 1
        serial = self._job_serial
        cancel = threading.Event()
        self._cancel_event = cancel
        self._workers += 1
        if spinner:
            self._show_spinner()
        else:
            self._busy = True
            self._stop_spin_widget()

        def run() -> None:
            error = None
            result = None
            try:
                result = work(cancel)
            except Exception as exc:
                error = exc
            self._done_queue.put((serial, cancel, error, result, done))

        threading.Thread(target=run, daemon=True).start()
        self._schedule_poll()

    def _schedule_poll(self) -> None:
        if self._polling:
            return
        self._polling = True
        self._poll_after = self.root.after(30, self._poll_jobs)

    def _poll_jobs(self) -> None:
        self._polling = False
        self._poll_after = None
        try:
            while True:
                serial, cancel, error, result, done = self._done_queue.get_nowait()
                self._finish_job(serial, cancel, error, result, done)
        except queue.Empty:
            pass
        finally:
            if self._workers:
                self._schedule_poll()

    def _finish_job(self, serial, cancel, error, result, done) -> None:
        pending = None
        try:
            if serial != self._job_serial:
                return
            self._inside_finish = True
            try:
                if not cancel.is_set() and error is None and result is not None:
                    done(result)
                elif error is not None and not cancel.is_set():
                    self.resolution.config(text=str(error))
            finally:
                self._inside_finish = False
            pending = self._pending
            self._pending = None
        finally:
            self._workers -= 1
            if serial == self._job_serial:
                if pending is not None:
                    self._launch(*pending)
                else:
                    self._hide_spinner()

    def _cancel_current(self) -> None:
        self._pending = None
        if self._cancel_event is not None:
            self._cancel_event.set()

    def _escape(self, _event=None) -> None:
        if self._busy:
            self._cancel_current()
            return
        self._clear_selection()

    def _build_spinner(self, parent: tk.Misc) -> None:
        self.spinner = ttk.Frame(parent, padding=12, style="Spinner.TFrame")
        self.spinner_label = ttk.Label(self.spinner, text="·", style="Spinner.TLabel")
        self.spinner_label.pack(pady=(0, 8))
        ttk.Button(self.spinner, text="Cancel", command=self._cancel_current).pack()

    def _show_spinner(self) -> None:
        self._busy = True
        parent = self.ab_canvas if self._on_ab_tab() else self.canvas
        if self.spinner.master is not parent:
            self._stop_spin_widget()
            self.spinner.destroy()
            self._build_spinner(parent)
        self.spinner.place(relx=0.5, rely=0.5, anchor="center")
        self.spinner.lift()
        self._spin()

    def _hide_spinner(self) -> None:
        self._busy = False
        self._cancel_event = None
        self._stop_spin_widget()

    def _stop_spin_widget(self) -> None:
        if self._spin_after is not None:
            self.root.after_cancel(self._spin_after)
            self._spin_after = None
        if self.spinner.winfo_manager():
            self.spinner.place_forget()

    def _spin(self) -> None:
        if not self._busy:
            return
        self._spin_step = (self._spin_step + 1) % 4
        self.spinner_label.config(text="·" * (self._spin_step + 1))
        self._spin_after = self.root.after(160, self._spin)

    def wait_idle(self, root: tk.Misc, timeout: float = 60) -> None:
        """Let worker results land. Tests use this instead of staying in mainloop."""
        import time

        deadline = time.time() + timeout
        while time.time() < deadline:
            root.update()
            if self._workers == 0 and not self._busy and self._pending is None:
                return
            time.sleep(0.02)
        raise TimeoutError("the calculation did not finish")

    def _rebuild_tabs(self, keep: str | None = None) -> None:
        self._building_tabs = True
        self.notebook.unbind("<<NotebookTabChanged>>")
        current = keep
        if current is None and self.notebook.select():
            current = self.notebook.tab(self.notebook.select(), "text")
        for tab in self.notebook.tabs():
            self.notebook.forget(tab)
        self._image_frames = []
        for view in self.views:
            frame = ttk.Frame(self.notebook)
            self.notebook.add(frame, text=view.label)
            self._image_frames.append(frame)
            if self.dual and view.key == "raw-dual":
                self.notebook.add(self.ab_frame, text=_AB_TAB)
        self.notebook.add(self.file_text.master, text=_INFO_TABS[0])
        self.notebook.add(self.raw_text.master, text=_INFO_TABS[1])
        self.notebook.add(self.meta_frame, text=_INFO_TABS[2])
        self.notebook.add(self.help_text.master, text=_INFO_TABS[3])
        names = self._tab_labels()
        chosen = names.index(current) if current in names else self.index
        self.notebook.select(chosen)
        self._building_tabs = False
        self.notebook.bind("<<NotebookTabChanged>>", self._tab_changed)
        self._show_selected_page()
        self._refresh_info()

    def _tab_changed(self, _event=None) -> None:
        if self._building_tabs or not self.notebook.select():
            return
        selected = self.notebook.index(self.notebook.select())
        view_index = self._view_for_tab(selected)
        if view_index is None:
            self._close_histogram()
            self.picture.pack_forget()
            self._update_tools()
            self._draw_mini()
            if self._on_ab_tab():
                self._enter_ab()
            else:
                self._leave_ab()
            return
        came_from_ab = self._placement_plane
        self._leave_ab()
        self._show_selected_page()
        if view_index != self.index:
            self._select(view_index, remember=not self._hold_anchor)
        elif came_from_ab:
            self._present_display()
            self._update_tools()
            self._draw_mini()
        else:
            self._update_tools()
            self._draw_mini()

    def _tab_labels(self) -> list[str]:
        labels = []
        for view in self.views:
            labels.append(view.label)
            if self.dual and view.key == "raw-dual":
                labels.append(_AB_TAB)
        labels.extend(_INFO_TABS)
        return labels

    def _view_for_tab(self, selected: int) -> int | None:
        """Picture index for a notebook tab. None for A/B Intensity and the info tabs."""
        cursor = 0
        for index, view in enumerate(self.views):
            if cursor == selected:
                return index
            cursor += 1
            if self.dual and view.key == "raw-dual":
                if cursor == selected:
                    return None
                cursor += 1
        return None

    def _on_ab_tab(self) -> bool:
        if not self.notebook.select():
            return False
        return self.notebook.tab(self.notebook.select(), "text") == _AB_TAB

    def _enter_ab(self) -> None:
        if not self._placement_plane:
            if not self._hold_anchor:
                self._remember_view()
            self._placement_plane = True
        self._request_split()

    def _leave_ab(self) -> None:
        if not self._placement_plane:
            return
        self._remember_view()
        self._placement_plane = False
        self._hold_anchor = True

    def _request_split(self) -> None:
        if not self.dual:
            return
        self._sync_ab_colors()
        if self._ab_gray_a is not None and self.dual_frame is not None:
            self._apply_plane_view()
            self._ab_render()
            self._ab_schedule()
            return
        if self.frame is None or self.path is None:
            return
        combined = self.frame
        half = self.dual_frame
        path = self.path

        def work(cancel):
            picture = half
            if picture is None:
                picture = load_cr3(path, 1)
                if cancel.is_set() or picture is None:
                    return None
            pictures = gray_pair(combined, picture)
            if cancel.is_set():
                return None
            return (picture if half is None else None, pictures)

        def done(result) -> None:
            if self.path != path:
                return
            loaded, pictures = result
            if loaded is not None:
                self.dual_frame = loaded
            self._ab_gray_a, self._ab_gray_ab, self._ab_gray_b = pictures
            if self._on_ab_tab():
                self._apply_plane_view()
                self._ab_render()
                self._ab_schedule()

        self._begin_job(work, done)

    def _sync_ab_colors(self) -> None:
        pattern = self.frame.pattern if self.frame is not None else "RGGB"
        choices = color_choices(pattern)
        self.ab_color_box.configure(values=choices)
        if self.ab_color.get() not in choices:
            self.ab_color.set(choices[0])

    def _ab_color_changed(self, _event=None) -> None:
        current = self._ab_color_index()
        if not self.fitted:
            plane = self._ab_plane()
            if plane is not None:
                height, width = plane.shape
                point = _unrotate_point(self.offset[0], self.offset[1], self.turns, width, height)
                point, self.scale = _ab_same_place(self._ab_shown_index, current, point, self.scale)
                self.offset = _rotate_point(point[0], point[1], self.turns, width, height)
        self._ab_shown_index = current
        self._ab_render()
        self._ab_schedule()
        self._ab_refresh_pointer()

    def _ab_layer_changed(self, _event=None) -> None:
        self._ab_render()
        self._ab_schedule()
        self._ab_refresh_pointer()
        self._ab_draw_sensor_rows()

    def _ab_right_name(self) -> str:
        return "AB" if self.ab_layer.get() == "AB-bayer" else "B"

    def _ab_tint_letter(self) -> str:
        pattern = self.frame.pattern if self.frame is not None else "RGGB"
        index = self._ab_color_index()
        if index >= len(pattern):
            return "G"
        return pattern[index]

    def _ab_right_caption(self) -> str:
        if self.ab_layer.get() == "AB-bayer":
            return "Bayer A+B"
        return "Calculated Bayer B"

    def _ab_color_index(self) -> int:
        pattern = self.frame.pattern if self.frame is not None else "RGGB"
        choices = color_choices(pattern)
        name = self.ab_color.get()
        if name not in choices:
            return 0
        return choices.index(name)

    def _ab_plane(self):
        layers = self._ab_layers()
        if layers is None:
            return None
        return layers[0]

    def _ab_layers(self):
        if self._ab_gray_a is None or self._ab_gray_ab is None or self._ab_gray_b is None:
            return None
        index = self._ab_color_index()
        ox, oy = index % 2, index // 2
        right = self._ab_gray_ab if self._ab_right_name() == "AB" else self._ab_gray_b
        return self._ab_gray_a[oy::2, ox::2], right[oy::2, ox::2]

    def _ab_shown_layers(self):
        layers = self._ab_layers()
        if layers is None:
            return None
        left, right = layers
        return clockwise(left, self.turns), clockwise(right, self.turns)

    def _ab_canvas_size(self) -> tuple[int, int]:
        width = self.ab_canvas.winfo_width()
        height = self.ab_canvas.winfo_height()
        if width <= 1 or height <= 1:
            return _CANVAS
        return width, height

    def _ab_scale_now(self, width: int, height: int) -> float:
        canvas_w, canvas_h = self._ab_canvas_size()
        if width <= 0 or height <= 0:
            return 1.0
        if self.fitted:
            return min(canvas_w / width, canvas_h / height)
        return self.scale

    def _ab_offset_now(self, width: int, height: int, scale: float) -> tuple[float, float]:
        if self.fitted:
            canvas_w, canvas_h = self._ab_canvas_size()
            return ((width - canvas_w / scale) / 2, (height - canvas_h / scale) / 2)
        return self.offset

    def _ab_to_image(self, x: float, y: float) -> tuple[float, float]:
        layers = self._ab_shown_layers()
        height, width = layers[0].shape
        scale = self._ab_scale_now(width, height)
        left, top = self._ab_offset_now(width, height, scale)
        return left + x / scale, top + y / scale

    def _ab_mosaic_rect(self):
        if self.fitted or self._ab_gray_a is None:
            return None
        shown = self._ab_shown_layers()
        plane = self._ab_plane()
        if shown is None or plane is None:
            return None
        height, width = shown[0].shape
        scale = self._ab_scale_now(width, height)
        left, top = self._ab_offset_now(width, height, scale)
        canvas_w, canvas_h = self._ab_canvas_size()
        rect = (left, top, left + canvas_w / scale, top + canvas_h / scale)
        plane_h, plane_w = plane.shape
        corners = (
            _unrotate_point(rect[0], rect[1], self.turns, plane_w, plane_h),
            _unrotate_point(rect[2], rect[1], self.turns, plane_w, plane_h),
            _unrotate_point(rect[0], rect[3], self.turns, plane_w, plane_h),
            _unrotate_point(rect[2], rect[3], self.turns, plane_w, plane_h),
        )
        xs = [point[0] for point in corners]
        ys = [point[1] for point in corners]
        ox, oy = self._ab_color_index() % 2, self._ab_color_index() // 2
        return (ox + 2 * min(xs), oy + 2 * min(ys), ox + 2 * max(xs), oy + 2 * max(ys))

    def _ab_configured(self, _event=None) -> None:
        if self._on_ab_tab() and self._ab_gray_a is not None:
            self._ab_render()
            if not self.fitted:
                self._ab_schedule()

    def _ab_render(self) -> None:
        layers = self._ab_shown_layers()
        if layers is None:
            return
        layer_a, layer_b = layers
        height, width = layer_a.shape
        canvas_w, canvas_h = self._ab_canvas_size()
        scale = self._ab_scale_now(width, height)
        left, top = self._ab_offset_now(width, height, scale)
        x0 = max(0, int(np.floor(left)))
        y0 = max(0, int(np.floor(top)))
        x1 = min(width, int(np.ceil(left + canvas_w / scale)))
        y1 = min(height, int(np.ceil(top + canvas_h / scale)))
        canvas = Image.new("RGB", (canvas_w, canvas_h), (30, 30, 30))
        if x0 < x1 and y0 < y1:
            dest_w = max(1, int(round((x1 - x0) * scale)))
            dest_h = max(1, int(round((y1 - y0) * scale)))
            dest_x = int(round((x0 - left) * scale))
            dest_y = int(round((y0 - top) * scale))
            letter = self._ab_tint_letter()
            image_a = Image.fromarray(tint_gray(layer_a[y0:y1, x0:x1], letter), "RGB").resize(
                (dest_w, dest_h), Image.Resampling.NEAREST
            )
            image_b = Image.fromarray(tint_gray(layer_b[y0:y1, x0:x1], letter), "RGB").resize(
                (dest_w, dest_h), Image.Resampling.NEAREST
            )
            canvas.paste(image_a, (dest_x, dest_y))
            wipe = int(round(self._ab_wipe * canvas_w))
            start = max(0, wipe - dest_x)
            if start < dest_w:
                canvas.paste(image_b.crop((start, 0, dest_w, dest_h)), (dest_x + start, dest_y))
        wipe = int(round(self._ab_wipe * canvas_w))
        draw = ImageDraw.Draw(canvas)
        draw.line((wipe, 0, wipe, canvas_h), fill=(255, 255, 255), width=2)
        _ab_side_label(draw, "Bayer A", 12, wipe - 8, "left")
        _ab_side_label(draw, self._ab_right_caption(), wipe + 8, canvas_w - 12, "right")
        self._ab_photo = ImageTk.PhotoImage(canvas, master=self.root)
        self.ab_canvas.delete("all")
        self.ab_canvas.create_image(0, 0, image=self._ab_photo, anchor="nw")
        self._place_ab_rotate()

    def _place_ab_rotate(self) -> None:
        image = self.rotate_icon if self.dual and self.frame is not None else self.rotate_icon_dim
        width, height = self._ab_canvas_size()
        self.ab_canvas.create_image(width - 12, height - 12, image=image, anchor="se", tags="rotate")

    def _ab_zoom_at(self, x: float, y: float, factor: float) -> None:
        layers = self._ab_shown_layers()
        if layers is None:
            return
        height, width = layers[0].shape
        old = self._ab_scale_now(width, height)
        ix, iy = self._ab_to_image(x, y)
        new = min(max(old * factor, _ZOOM_MIN), _ZOOM_MAX)
        self.fitted = False
        self.scale = new
        self.offset = (ix - x / new, iy - y / new)
        self._ab_render()
        self._ab_schedule()

    def _ab_wheel(self, event) -> None:
        self._ab_zoom_at(event.x, event.y, _WHEEL if event.delta > 0 else 1 / _WHEEL)

    def _ab_press(self, event) -> None:
        if "rotate" in self.ab_canvas.gettags("current"):
            self._rotate()
            return
        canvas_w = self._ab_canvas_size()[0]
        if abs(event.x - self._ab_wipe * canvas_w) <= 8:
            self._ab_drag = ("wipe",)
            return
        layers = self._ab_shown_layers()
        if layers is None:
            return
        height, width = layers[0].shape
        scale = self._ab_scale_now(width, height)
        self.fitted = False
        self.scale = scale
        self.offset = self._ab_offset_now(width, height, scale)
        self._ab_drag = ("pan", event.x, event.y, self.offset)

    def _ab_motion(self, event) -> None:
        if not self._ab_drag:
            return
        if self._ab_drag[0] == "wipe":
            canvas_w = max(self._ab_canvas_size()[0], 1)
            self._ab_wipe = min(1.0, max(0.0, event.x / canvas_w))
            self._ab_render()
            self._ab_pointer(event)
            return
        _kind, x, y, (origin_x, origin_y) = self._ab_drag
        self.offset = (
            origin_x - (event.x - x) / self.scale,
            origin_y - (event.y - y) / self.scale,
        )
        self._ab_render()
        self._ab_pointer(event)

    def _ab_pointer(self, event) -> None:
        self._ab_pointer_at = (event.x, event.y)
        self._ab_show_sample(event.x, event.y)

    def _ab_refresh_pointer(self) -> None:
        if self._ab_pointer_at is None:
            return
        self._ab_show_sample(*self._ab_pointer_at)

    def _ab_clear_readout(self) -> None:
        self._ab_pointer_at = None
        self.ab_place.config(text="")
        self._ab_sensor_rows = ()
        self._ab_draw_sensor_rows()

    def _ab_show_sample(self, x: float, y: float) -> None:
        place, rows = self._ab_sample(x, y)
        self.ab_place.config(text=place)
        self._ab_sensor_rows = rows
        self._ab_draw_sensor_rows()

    def _ab_sample(self, x: float, y: float):
        if self.frame is None or self.dual_frame is None or self._ab_shown_layers() is None:
            return "", ()
        image_x, image_y = self._ab_to_image(x, y)
        shown = self._ab_shown_layers()
        plane = self._ab_plane()
        shown_h, shown_w = shown[0].shape
        plane_h, plane_w = plane.shape
        column = int(np.floor(image_x))
        row = int(np.floor(image_y))
        if column < 0 or row < 0 or column >= shown_w or row >= shown_h:
            return "", ()
        plane_x, plane_y = _unrotate_index(column, row, self.turns, plane_w, plane_h)
        origin_x, origin_y = self._ab_color_index() % 2, self._ab_color_index() // 2
        mosaic_x = origin_x + 2 * plane_x
        mosaic_y = origin_y + 2 * plane_y
        height, width = self.frame.bayer.shape
        if mosaic_x < 0 or mosaic_y < 0 or mosaic_x >= width or mosaic_y >= height:
            return "", ()
        tile = (mosaic_y % 2) * 2 + (mosaic_x % 2)
        black = plane_black(self.frame, tile)
        white = int(self.frame.white_level)
        combined, half_a, calculated = sample_triple(
            int(self.frame.bayer[mosaic_y, mosaic_x]),
            int(self.dual_frame.bayer[mosaic_y, mosaic_x]),
            black,
        )
        third = combined if self._ab_right_name() == "AB" else calculated
        rows = (
            ("AB", combined, black, white),
            ("A", half_a, black, white),
            ("B", third, black, white),
        )
        return f"{mosaic_x} x {mosaic_y}", rows

    def _ab_draw_sensor_rows(self) -> None:
        show_b = self.ab_layer.get() != "AB-bayer"
        if show_b:
            self.ab_sensor_b.grid()
        else:
            self.ab_sensor_b.grid_remove()
        canvases = (self.ab_sensor_ab, self.ab_sensor_a, self.ab_sensor_b)
        if len(self._ab_sensor_rows) != 3:
            for canvas in canvases:
                self._draw_sensor_line(canvas, "", None, None, None)
            return
        for canvas, row in zip(canvases, self._ab_sensor_rows, strict=True):
            if canvas is self.ab_sensor_b and not show_b:
                self._draw_sensor_line(canvas, "", None, None, None)
                continue
            label, value, black, white = row
            self._draw_sensor_line(canvas, label, value, black, white)

    def _ab_release(self, _event=None) -> None:
        kind = self._ab_drag[0] if self._ab_drag else None
        self._ab_drag = None
        if kind == "pan":
            self._ab_schedule()

    def _ab_schedule(self) -> None:
        if self._ab_after is not None:
            self.root.after_cancel(self._ab_after)
        self._ab_after = self.root.after(200, self._ab_refresh_plots)

    def _ab_refresh_plots(self) -> None:
        self._ab_after = None
        if self.frame is None or self.dual_frame is None or not self._on_ab_tab():
            return
        rect = self._ab_mosaic_rect()
        self._ab_last_rect = rect
        color = self.ab_color.get()
        combined = self.frame
        half = self.dual_frame
        self._ab_serial += 1
        serial = self._ab_serial

        def work(cancel):
            report = analyze(combined, half, color, rect, right=self._ab_right_name())
            if cancel.is_set():
                return None
            return serial, report

        def done(result) -> None:
            if result[0] != self._ab_serial or not self._on_ab_tab():
                return
            self._show_report(result[1])

        self._begin_job(work, done, spinner=False)

    def _show_report(self, report) -> None:
        self._draw_ab_plot(report)
        self._draw_ab_levels(report)

    def _draw_ab_plot(self, report) -> None:
        canvas = self.ab_plot
        canvas.delete("all")
        width = max(canvas.winfo_width(), 320)
        height = max(canvas.winfo_height(), 360)
        pad_l, pad_t, pad_b = 28, 8, 28
        size = min(width - pad_l - 8, height - pad_t - pad_b)
        image = Image.fromarray(plot_image(report), "RGB").resize((size, size), Image.Resampling.NEAREST)
        self._ab_plot_photo = ImageTk.PhotoImage(image)
        canvas.create_image(pad_l, pad_t, image=self._ab_plot_photo, anchor="nw")
        axis = report.axis_max or 1.0

        def point(along_a: float, along_b: float) -> tuple[float, float]:
            return pad_l + along_a / axis * size, pad_t + (1 - along_b / axis) * size

        lines = (
            (axis, axis, "#e6e6e6", "1:1"),
            (axis, axis / 2, "#ffb030", "2:1"),
            (axis / 2, axis, "#30a8ff", "1:2"),
        )
        for end_a, end_b, color, label in lines:
            x0, y0 = point(0, 0)
            x1, y1 = point(end_a, end_b)
            canvas.create_line(x0, y0, x1, y1, fill=color)
            canvas.create_text(x1 - 4, y1 + 10, text=label, fill=color, anchor="e")
        up = self._ab_right_name()
        canvas.create_text(pad_l + size / 2, pad_t + size + 14, text="A", fill=_FG)
        canvas.create_text(8, pad_t + size / 2, text=up, fill=_FG, angle=90)

    def _draw_ab_levels(self, report) -> None:
        canvas = self.ab_levels
        canvas.delete("all")
        width = max(canvas.winfo_width(), 320)
        height = max(canvas.winfo_height(), 120)
        series_a = report.levels_a.astype(np.float64)
        series_b = report.levels_b.astype(np.float64)
        peak = max(float(series_a.max()), float(series_b.max()), 1.0)
        canvas.create_text(8, 6, text="A", fill="#ffb030", anchor="nw")
        canvas.create_text(24, 6, text=self._ab_right_name(), fill="#30a8ff", anchor="nw")
        plot_bottom = height - 18

        def draw(series: np.ndarray, color: str) -> None:
            if series.size < 2:
                return
            coords = []
            last = series.size - 1
            for index, value in enumerate(series):
                x = 8 + index / last * (width - 16)
                y = plot_bottom - value / peak * (plot_bottom - 22)
                coords.extend((x, y))
            canvas.create_line(*coords, fill=color, width=2)

        draw(series_a, "#ffb030")
        draw(series_b, "#30a8ff")
        low = report.levels_low
        high = report.levels_high
        mid = (low + high) / 2
        canvas.create_text(8, height - 2, text=_intensity_tick(low), fill=_FG, anchor="sw")
        canvas.create_text(width / 2, height - 2, text=_intensity_tick(mid), fill=_FG, anchor="s")
        canvas.create_text(width - 8, height - 2, text=_intensity_tick(high), fill=_FG, anchor="se")

    def _show_selected_page(self) -> None:
        if not self.notebook.select():
            return
        selected = self.notebook.index(self.notebook.select())
        view_index = self._view_for_tab(selected)
        if view_index is not None:
            self.picture.pack(in_=self._image_frames[view_index], fill=tk.BOTH, expand=True)

    def _window_title(self) -> str:
        return self.path.name if self.path is not None else "CR3"

    def _view_key(self) -> str:
        if not self.views:
            return ""
        return self.views[self.index].key

    def _is_bayer(self, key: str | None = None) -> bool:
        if key is None:
            key = self._view_key()
        return key in {"raw", "raw-dual"}

    def _is_camera(self, key: str | None = None) -> bool:
        if key is None:
            key = self._view_key()
        return key in {"camera", "camera-dual"}

    def _active_shot(self, key: str | None = None) -> int:
        if key is None:
            key = self._view_key()
        return 1 if key in {"raw-dual", "camera-dual"} else 0

    def _active_frame(self):
        if self._active_shot() == 1:
            return self.dual_frame
        return self.frame

    def _viewing_image(self) -> bool:
        if self.frame is None or not self.views or not self.notebook.select():
            return False
        return self._view_for_tab(self.notebook.index(self.notebook.select())) is not None

    def _seed_drives(self) -> None:
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:/")
            if drive.exists():
                self._add_folder_node("", drive)

    def _folder_iid(self, folder: Path) -> str:
        return folder.resolve().as_posix()

    def _add_folder_node(self, parent: str, folder: Path) -> str:
        iid = self._folder_iid(folder)
        if self.folder_tree.exists(iid):
            return iid
        label = str(folder) if folder.parent == folder else folder.name
        self.folder_tree.insert(parent, "end", iid=iid, text=label)
        self.folder_tree.insert(iid, "end", iid=f"dummy:{iid}", text="")
        return iid

    def _populate_children(self, folder: Path) -> None:
        iid = self._folder_iid(folder)
        dummy = f"dummy:{iid}"
        if not self.folder_tree.exists(dummy):
            return
        self.folder_tree.delete(dummy)
        self._reload_children(folder)

    def _reload_children(self, folder: Path) -> None:
        iid = self._folder_iid(folder)
        if not self.folder_tree.exists(iid):
            return
        try:
            children = sorted(
                (item for item in folder.iterdir() if item.is_dir()),
                key=lambda item: item.name.lower(),
            )
        except OSError:
            return
        listed = []
        for child in children:
            child_iid = self._folder_iid(child)
            if child_iid == iid:
                continue
            if self.folder_tree.exists(child_iid) and self.folder_tree.parent(child_iid) != iid:
                continue
            listed.append(child_iid)
        wanted = set(listed)
        for child_iid in list(self.folder_tree.get_children(iid)):
            if child_iid not in wanted:
                self.folder_tree.delete(child_iid)
        for index, child_iid in enumerate(listed):
            self._add_folder_node(iid, Path(child_iid))
            self.folder_tree.move(child_iid, iid, index)

    def _forget_refresh(self, event) -> None:
        if event.widget is self.root:
            self.root.unbind_all("<F5>")
            self._busy = False
            if self._spin_after is not None:
                self.root.after_cancel(self._spin_after)
                self._spin_after = None
            if self._poll_after is not None:
                self.root.after_cancel(self._poll_after)
                self._poll_after = None
            if self._ab_after is not None:
                self.root.after_cancel(self._ab_after)
                self._ab_after = None

    def _refresh_lists(self, _event=None):
        """Reread the open folder tree and the CR3 files in the current folder."""
        self._filling = True
        try:
            self._refresh_drives()
            self._refresh_populated("")
        finally:
            self._filling = False
        self._fill_files(self.folder)
        return "break"

    def _refresh_drives(self) -> None:
        present = set()
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:/")
            if not drive.exists():
                continue
            present.add(self._folder_iid(drive))
            self._add_folder_node("", drive)
        for iid in list(self.folder_tree.get_children("")):
            if iid not in present:
                self.folder_tree.delete(iid)

    def _refresh_populated(self, parent: str) -> None:
        for iid in list(self.folder_tree.get_children(parent)):
            if not self.folder_tree.exists(iid) or iid.startswith("dummy:"):
                continue
            if not self.folder_tree.exists(f"dummy:{iid}"):
                self._reload_children(Path(iid))
            if self.folder_tree.exists(iid):
                self._refresh_populated(iid)

    def _reveal_folder(self, folder: Path) -> None:
        chain: list[Path] = []
        node = folder.resolve()
        while True:
            chain.append(node)
            if node.parent == node:
                break
            node = node.parent
        parent = ""
        for path in reversed(chain):
            iid = self._add_folder_node(parent, path)
            if path != chain[0]:
                self._populate_children(path)
                self.folder_tree.item(iid, open=True)
            parent = iid
        current = self._folder_iid(folder)
        self.folder_tree.selection_set(current)
        self.folder_tree.focus(current)
        self.folder_tree.see(current)

    def _open_folder_node(self, _event=None) -> None:
        iid = self.folder_tree.focus()
        if not iid or iid.startswith("dummy:"):
            return
        self._populate_children(Path(iid))

    def _choose_folder(self, _event=None) -> None:
        if self._filling:
            return
        selected = self.folder_tree.selection()
        if not selected or selected[0].startswith("dummy:"):
            return
        folder = Path(selected[0]).resolve()
        if folder == self.folder:
            return
        self._fill_files(folder)

    def _fill_files(self, folder: Path) -> None:
        folder = folder.resolve()
        self.folder = folder
        self._filling = True
        self._reveal_folder(folder)
        self.file_list.delete(0, tk.END)
        self._file_entries = []
        try:
            children = list(folder.iterdir())
        except OSError as exc:
            messagebox.showerror("CR3", str(exc), parent=self.root)
            children = []
        pictures = sorted(
            (item for item in children if item.is_file() and item.suffix.lower() == ".cr3"),
            key=lambda item: item.name.lower(),
        )
        for item in pictures:
            self.file_list.insert(tk.END, item.name)
            self._file_entries.append(item)
        self._mark_current()
        self._filling = False

    def _mark_current(self) -> None:
        if self.path is None:
            return
        for index, entry in enumerate(self._file_entries):
            if entry.is_file() and entry.resolve() == self.path.resolve():
                self.file_list.selection_clear(0, tk.END)
                self.file_list.selection_set(index)
                self.file_list.see(index)
                return

    def _choose_entry(self, _event=None) -> None:
        if self._filling:
            return
        chosen = self.file_list.curselection()
        if not chosen:
            return
        entry = self._file_entries[chosen[0]]
        if self.path is not None and entry.resolve() == self.path.resolve():
            return
        self._load_path(entry)

    def _choose_zoom(self, _event=None) -> None:
        if self._on_ab_tab():
            self._choose_ab_zoom()
            return
        if not self._viewing_image():
            return
        choice = self.zoom_var.get()
        if choice == "Fit":
            self._anchor = None
            self.fitted = True
            self._fit()
            return
        self._zoom_to(_ZOOM_SCALE[choice])

    def _choose_ab_zoom(self) -> None:
        choice = self.zoom_var.get()
        if choice == "Fit":
            self.fitted = True
            self._anchor = None
            self._ab_render()
            self._ab_schedule()
            return
        self._ab_zoom_to(_ZOOM_SCALE[choice])

    def _ab_zoom_to(self, scale: float) -> None:
        layers = self._ab_shown_layers()
        if layers is None:
            return
        canvas_w, canvas_h = self._ab_canvas_size()
        center_x, center_y = self._ab_to_image(canvas_w / 2, canvas_h / 2)
        self.fitted = False
        self.scale = scale
        self.offset = (center_x - canvas_w / 2 / scale, center_y - canvas_h / 2 / scale)
        self._ab_render()
        self._ab_schedule()

    def _zoom_fit_key(self, _event=None) -> None:
        self.zoom_var.set("Fit")
        if self._on_ab_tab():
            self._choose_ab_zoom()
            return
        self._choose_zoom()

    def _zoom_100_key(self, _event=None) -> None:
        self.zoom_var.set("100 %")
        if self._on_ab_tab():
            layers = self._ab_shown_layers()
            if layers is None:
                return
            height, width = layers[0].shape
            canvas_w, canvas_h = self._ab_canvas_size()
            self.fitted = False
            self.scale = 1.0
            self.offset = (width / 2 - canvas_w / 2, height / 2 - canvas_h / 2)
            self._ab_render()
            self._ab_schedule()
            return
        self._choose_zoom()

    def _remember_view(self) -> None:
        """Keep the visible fraction of the picture across the next reload."""
        if self.fitted or self.scale <= 0:
            self._anchor = None
            return
        if self._placement_plane:
            shown = self._ab_shown_layers()
            if shown is None:
                self._anchor = None
                return
            height, width = shown[0].shape
            canvas_w, canvas_h = self._ab_canvas_size()
            center_x = self.offset[0] + canvas_w / (2 * self.scale)
            center_y = self.offset[1] + canvas_h / (2 * self.scale)
        else:
            if self.display is None:
                self._anchor = None
                return
            height, width = self.display.shape[:2]
            canvas_w, canvas_h = self._canvas_size()
            center_x, center_y = self._to_image(canvas_w / 2, canvas_h / 2)
        if width <= 0 or height <= 0:
            self._anchor = None
            return
        self._anchor = (
            center_x / width,
            center_y / height,
            (canvas_w / self.scale) / width,
            (canvas_h / self.scale) / height,
        )

    def _apply_plane_view(self) -> None:
        """Lay the shared fraction onto the rotated color plane."""
        shown = self._ab_shown_layers()
        if shown is None:
            return
        self._hold_anchor = False
        if self.fitted or self._anchor is None:
            return
        frac_x, frac_y, frac_w, _frac_h = self._anchor
        self._anchor = None
        height, width = shown[0].shape
        canvas_w, canvas_h = self._ab_canvas_size()
        if frac_w <= 0 or width <= 0 or height <= 0:
            self.fitted = True
            return
        self.scale = min(max(canvas_w / (frac_w * width), _ZOOM_MIN), max(_ZOOM_MAX, self.scale))
        self.offset = (
            frac_x * width - canvas_w / (2 * self.scale),
            frac_y * height - canvas_h / (2 * self.scale),
        )
        self.fitted = False

    def _restore_view(self) -> None:
        anchor = self._anchor
        self._anchor = None
        self._hold_anchor = False
        if self.display is None or anchor is None:
            self._fit()
            return
        frac_x, frac_y, frac_w, _frac_h = anchor
        height, width = self.display.shape[:2]
        canvas_w, canvas_h = self._canvas_size()
        if frac_w <= 0 or width <= 0 or height <= 0:
            self._fit()
            return
        self.scale = min(max(canvas_w / (frac_w * width), _ZOOM_MIN), max(_ZOOM_MAX, self.scale))
        self.offset = (
            frac_x * width - canvas_w / (2 * self.scale),
            frac_y * height - canvas_h / (2 * self.scale),
        )
        self.fitted = False
        self._render()

    def _select(self, index: int, remember: bool = True) -> None:
        if remember:
            self._remember_view()
        self.index = index
        if not self._has_rgb_picture():
            self._close_histogram()
        self.selection = None
        self._region_text = None
        self._show_current()
        self._set_readout("", "")

    def _load_path(self, path) -> None:
        file_path = Path(path)

        def work(cancel):
            frame = load_cr3(file_path)
            if cancel.is_set():
                return None
            contents = read_contents(file_path)
            if cancel.is_set():
                return None
            try:
                rows = read_metadata(file_path)
                error = None
            except Exception as exc:
                rows = ()
                error = str(exc)
            if cancel.is_set():
                return None
            return frame, contents, rows, error

        def done(result) -> None:
            frame, contents, rows, error = result
            self._remember_view()
            if self._placement_plane:
                self._hold_anchor = True
                self._placement_plane = False
            previous = self.views[self.index] if self.views else None
            kept_tab = ""
            if self.notebook.select():
                kept_tab = self.notebook.tab(self.notebook.select(), "text")
            self.path = file_path
            self.frame = frame
            self.contents = contents
            self.dual = has_dual_raw(file_path)
            self.views = image_views(contents, self.dual)
            stay = kept_tab == _AB_TAB and self.dual
            self.camera_linear = None
            self.dual_frame = None
            self.dual_linear = None
            self._ab_gray_a = None
            self._ab_gray_ab = None
            self._ab_gray_b = None
            self._ab_photo = None
            self._ab_plot_photo = None
            self._ab_wipe = 0.5
            self._ab_last_rect = None
            choices = color_choices(frame.pattern)
            if not stay or self.ab_color.get() not in choices:
                self.ab_color.set(choices[0])
            self._ab_shown_index = choices.index(self.ab_color.get())
            self.cam_to_xyz = None
            self._demo_cache = {}
            self._dual_demo_cache = {}
            self._jpegs = {}
            self._base_mask = None
            self.clip_mask = None
            self._charts = ()
            self._metadata_rows = rows
            self._metadata_error = error
            self.selection = None
            self._region_text = None
            self.turns = 0
            self.index = _matching_index(self.views, previous, self.index) if previous is not None else 0
            self.root.title(self._window_title())
            if self.path.resolve().parent != self.folder:
                self._fill_files(self.path.parent)
            else:
                self._mark_current()
            self._rebuild_tabs(_AB_TAB if stay else self.views[self.index].label)
            self._refresh_info()
            if stay:
                self._placement_plane = True
                self._request_split()
            else:
                self._show_current()
            self._set_readout("", "")
            if self.on_loaded is not None:
                self.on_loaded(self.path, self.frame, self.contents)

        self._begin_job(work, done)

    def _refresh_display(self) -> None:
        view = self.views[self.index]
        self._base_display = self._jpeg_array(view)
        self._base_sensor = None
        self._base_mask = None
        self._apply_turn()

    def _request_picture(self) -> None:
        view = self.views[self.index]
        path = self.path
        gamma = self.gamma_var.get()
        space = self.space_var.get()
        method = self.demo_var.get()
        shot = self._active_shot(view.key)
        frame = self.dual_frame if shot else self.frame
        bayer = self._is_bayer(view.key)
        need_meta = self._metadata_rows is None and path is not None

        def work(cancel):
            picture = frame
            if shot and picture is None:
                picture = load_cr3(path, shot)
                if cancel.is_set() or picture is None:
                    return None
            if bayer:
                image, sensor, marks = raw_collage(picture, gamma)
                if cancel.is_set():
                    return None
                built = ("raw", image, sensor, None, None, marks)
            else:
                store = self._dual_demo_cache if shot else self._demo_cache
                linear = (self.dual_linear if shot else self.camera_linear) if method == "2×2" else store.get(method)
                if linear is None:
                    if method == "2×2":
                        linear = camera_linear(picture)
                    elif method == "Nearest neighbor":
                        linear = nearest_linear(picture)
                    else:
                        linear = demosaic_linear(path, method, shot)
                if cancel.is_set() or linear is None:
                    return None
                matrix = camera_to_xyz_matrix(picture.rgb_xyz_matrix)
                colored = linear_colorspace(linear, matrix, space)
                if cancel.is_set():
                    return None
                image = np.ascontiguousarray(encode_display(colored, space))
                built = ("camera", image, None, linear, matrix, clip_mask(colored))
            meta = None
            if need_meta and not cancel.is_set():
                try:
                    meta = (read_metadata(path), None)
                except Exception as exc:
                    meta = ((), str(exc))
                if cancel.is_set():
                    return None
            return (*built, picture if shot else None, meta)

        def done(result) -> None:
            if not self.views or self.views[self.index].key != view.key:
                return
            kind, image, sensor, linear, matrix, mask, loaded, meta = result
            if loaded is not None:
                self.dual_frame = loaded
            if kind == "camera":
                if shot:
                    if method == "2×2":
                        self.dual_linear = linear
                    else:
                        self._dual_demo_cache[method] = linear
                elif method == "2×2":
                    self.camera_linear = linear
                else:
                    self._demo_cache[method] = linear
                self.cam_to_xyz = matrix
            self._base_display = image
            self._base_sensor = sensor
            self._base_mask = mask
            if meta is not None:
                self._metadata_rows, self._metadata_error = meta
                self._refresh_info()
            self._apply_turn()
            self._present_display()

        self._begin_job(work, done)

    def _apply_turn(self) -> None:
        turn = rotate_tiles if self._is_bayer() else clockwise
        self.display = turn(self._base_display, self.turns)
        self.sensor = turn(self._base_sensor, self.turns)
        self.clip_mask = turn(self._base_mask, self.turns)

    def _linear(self):
        method = self.demo_var.get()
        shot = self._active_shot()
        frame = self.dual_frame if shot else self.frame
        if frame is None:
            return None
        if method == "2×2":
            if shot:
                if self.dual_linear is None:
                    self.dual_linear = camera_linear(frame)
                return self.dual_linear
            if self.camera_linear is None:
                self.camera_linear = camera_linear(frame)
            return self.camera_linear
        store = self._dual_demo_cache if shot else self._demo_cache
        cached = store.get(method)
        if cached is None:
            if method == "Nearest neighbor":
                cached = nearest_linear(frame)
            else:
                cached = demosaic_linear(self.path, method, shot)
            store[method] = cached
        return cached

    def _shown_linear(self):
        if self._active_frame() is None:
            return None
        image = self._linear()
        if image is None:
            return None
        return clockwise(image, self.turns)

    def _rotate(self) -> None:
        if self._on_ab_tab():
            if self._ab_gray_a is None:
                return
            self.turns = (self.turns + 1) % 4
            self.fitted = True
            self.zoom_var.set("Fit")
            self._anchor = None
            self._ab_render()
            self._ab_schedule()
            return
        if not self._viewing_image():
            return
        self.turns = (self.turns + 1) % 4
        self.selection = None
        self._region_text = None
        self._apply_turn()
        self.fitted = True
        self._fit()
        self._update_tools()
        self._set_readout("", "")
        self._refresh_histogram()

    def _jpeg_array(self, view: ImageView) -> np.ndarray:
        key = id(view.jpeg)
        cached = self._jpegs.get(key)
        if cached is None:
            image = Image.open(io.BytesIO(view.jpeg)).convert("RGB")
            cached = np.asarray(image, dtype=np.uint8)
            self._jpegs[key] = cached
        return cached

    def _toggle_gamma(self) -> None:
        if not self._is_bayer():
            return
        self._region_text = None
        self._request_picture()

    def _toggle_clip(self) -> None:
        self._render()

    def _change_color(self) -> None:
        if not self._is_camera():
            return
        self._region_text = None
        self._request_picture()

    def _change_demo(self) -> None:
        if not self._is_camera():
            return
        self._remember_view()
        self.selection = None
        self._region_text = None
        self._set_readout("", "")
        self._request_picture()

    def _update_tools(self) -> None:
        viewing = self._viewing_image()
        key = self.views[self.index].key if viewing else ""
        for widget in (self.gamma_button, self.space_combo, self.demo_combo, self.clip_button):
            widget.pack_forget()
        if key in {"raw", "raw-dual"}:
            self.gamma_button.pack(side=tk.LEFT, padx=2)
            self.clip_button.pack(side=tk.LEFT, padx=2)
            self.sensor_line.grid(row=0, column=1, sticky="ew")
        else:
            self.sensor_line.delete("all")
            self.sensor_line.grid_remove()
        if key in {"camera", "camera-dual"}:
            self.space_combo.pack(side=tk.LEFT, padx=2)
            self.demo_combo.pack(side=tk.LEFT, padx=2)
            self.clip_button.pack(side=tk.LEFT, padx=2)
        state = "readonly" if viewing else "disabled"
        self.zoom_combo.configure(state=state)
        ab_state = "readonly" if self._on_ab_tab() and self.frame is not None else "disabled"
        self.ab_zoom_combo.configure(state=ab_state)
        self._place_rotate_icon()
        if self.display is not None:
            height, width = self.display.shape[:2]
            self.resolution.config(text=f"{width} x {height}")

    def _canvas_size(self) -> tuple[int, int]:
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width <= 1 or height <= 1:
            return _CANVAS
        return width, height

    def _configure(self, _event) -> None:
        if self.display is None:
            return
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
        if "rotate" in self.canvas.gettags("current"):
            self._rotate()
            return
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

    def _set_readout(
        self,
        place: str = "",
        colors: str = "",
        sensor: float | None = None,
        black: int | None = None,
    ) -> None:
        self.place_label.config(text=place)
        self.color_label.config(text=colors)
        self._sensor_mark = (sensor, black)
        self._draw_sensor(sensor, black)

    def _redraw_sensor(self, _event=None) -> None:
        sensor, black = self._sensor_mark
        self._draw_sensor(sensor, black)

    def _draw_sensor(self, value: float | None, black: int | None) -> None:
        if self._active_frame() is None or not self._is_bayer():
            self._draw_sensor_line(self.sensor_line, "Sensor:", None, None, None)
            return
        white = int(self._active_frame().white_level)
        self._draw_sensor_line(
            self.sensor_line,
            "Sensor:",
            value,
            black,
            white,
            precise=self.selection is not None,
        )

    def _draw_sensor_line(
        self,
        canvas: tk.Canvas,
        label: str,
        value: float | None,
        black: int | None,
        white: int | None,
        precise: bool = False,
    ) -> None:
        canvas.delete("all")
        if value is None or black is None or white is None:
            return
        width = canvas.winfo_width()
        if width <= 1:
            width = 280
        y = 11
        gap = 6
        label_item = canvas.create_text(2, y, text=label, anchor="w", fill=_FG)
        label_right = canvas.bbox(label_item)[2]
        sample = f"{value:.1f}" if precise else str(int(round(value)))
        sample_item = canvas.create_text(label_right + gap, y, text=sample, anchor="w", fill=_FG)
        sample_right = canvas.bbox(sample_item)[2]
        black_item = canvas.create_text(sample_right + gap, y, text=str(black), anchor="w", fill=_FG)
        black_right = canvas.bbox(black_item)[2]
        white_item = canvas.create_text(width - 2, y, text=str(white), anchor="e", fill=_FG)
        white_left = canvas.bbox(white_item)[0]
        left = black_right + gap
        right = max(white_left - gap, left + 8)
        canvas.create_line(left, y, right, y, fill="#9a9a9a", width=2)
        mark = left + sensor_fraction(value, black, white) * (right - left)
        if value <= black:
            canvas.create_polygon(left, y, left + 8, y - 5, left + 8, y + 5, fill="#ffdd33")
        elif value >= white:
            canvas.create_polygon(right, y, right - 8, y - 5, right - 8, y + 5, fill="#ffdd33")
        else:
            canvas.create_line(mark, y - 6, mark, y + 6, fill="#ffdd33", width=2)

    def _show_readout(self) -> None:
        if self.selection is None:
            return
        if self._region_text is None:
            self._region_text = self._region_readout()
        self._set_readout(*self._region_text)

    def _pixel_text(self, x: float, y: float) -> tuple[str, str]:
        ix = int(np.floor(x))
        iy = int(np.floor(y))
        if self.display is None:
            return "", "", None, None
        height, width = self.display.shape[:2]
        if ix < 0 or iy < 0 or ix >= width or iy >= height:
            return "", "", None, None
        kind = self.views[self.index].key
        if self._is_camera(kind):
            shown = self._shown_linear()
            matrix = self.cam_to_xyz
            if (
                matrix is None
                or shown is None
                or np.ndim(matrix) < 2
                or shown.shape[:2] != self.display.shape[:2]
            ):
                return "", "", None, None
            rgb = linear_colorspace(
                shown[iy, ix].astype(np.float64),
                self.cam_to_xyz,
                self.space_var.get(),
            )
            place, colors = format_readout("camera", (ix, iy), rgb, space=self.space_var.get())
            return place, colors, None, None
        if self._is_bayer(kind):
            frame = self._active_frame()
            if frame is None or self.sensor is None or tuple(self.sensor.shape[:2]) != (height, width):
                return "", "", None, None
            place, colors = format_readout("raw", (ix, iy), self.display[iy, ix])
            return place, colors, float(self.sensor[iy, ix]), plane_black(
                frame, _quadrant(ix, iy, height, width)
            )
        place, colors = format_readout("jpeg", (ix, iy), self.display[iy, ix])
        return place, colors, None, None

    def _region_readout(self) -> tuple[str, str]:
        if self.display is None:
            return "", "", None, None
        height, width = self.display.shape[:2]
        bounds = pixel_bounds(self.selection, height, width)
        if bounds is None:
            return "", "", None, None
        x0, y0, x1, y1 = bounds
        kind = self.views[self.index].key
        if self._is_camera(kind):
            shown = self._shown_linear()
            if self.cam_to_xyz is None or shown is None or np.ndim(self.cam_to_xyz) < 2:
                return "", "", None, None
            linear = linear_colorspace(
                shown[y0:y1, x0:x1],
                self.cam_to_xyz,
                self.space_var.get(),
            )
            rgb = np.asarray(linear, dtype=np.float64).reshape(-1, 3).mean(axis=0)
            place, colors = format_readout("camera", bounds, rgb, space=self.space_var.get())
            return place, colors, None, None
        rgb = self.display[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
        place, colors = format_readout(kind, bounds, rgb)
        frame = self._active_frame()
        if not self._is_bayer(kind) or frame is None or self.sensor is None or tuple(self.sensor.shape[:2]) != (height, width):
            return place, colors, None, None
        return (
            place,
            colors,
            float(self.sensor[y0:y1, x0:x1].mean()),
            plane_black(frame, _quadrant((x0 + x1) // 2, (y0 + y1) // 2, height, width)),
        )

    def _place_rotate_icon(self) -> None:
        self.canvas.delete("rotate")
        image = self.rotate_icon if self._viewing_image() else self.rotate_icon_dim
        width, height = self._canvas_size()
        self.canvas.create_image(width - 12, height - 12, image=image, anchor="se", tags="rotate")

    def _render(self) -> None:
        if self.display is None:
            self._place_rotate_icon()
            return
        width, height = self._canvas_size()
        self.photo = ImageTk.PhotoImage(Image.fromarray(self._viewport(width, height)), master=self.root)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
        if self.selection is not None:
            x0, y0 = self._to_canvas(self.selection[0], self.selection[1])
            x1, y1 = self._to_canvas(self.selection[2], self.selection[3])
            self.canvas.create_rectangle(x0, y0, x1, y1, outline="#ffdd33", width=2)
        self._place_rotate_icon()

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
        crop = np.array(self.display[top:bottom, left:right], copy=True)
        if self.clip_var.get() and self.clip_mask is not None and self.views:
            key = self.views[self.index].key
            view = self.clip_mask[top:bottom, left:right]
            if key in {"camera", "camera-dual"}:
                crop[view] = (255, 0, 0)
            elif key in {"raw", "raw-dual"}:
                crop[view == 1] = (88, 0, 128)
                crop[view == 2] = (176, 0, 255)
                crop[view == 3] = (128, 111, 26)
                crop[view == 4] = (255, 221, 51)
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
        return self._charts

    def _request_histogram(self) -> None:
        if self.frame is None or not self._has_rgb_picture() or self.display is None:
            self._charts = ()
            self._draw_mini()
            self._close_histogram()
            return
        kind = self.views[self.index].key
        image = self._shown_linear() if self._is_camera(kind) else self.display
        if image is None:
            return
        space = self.space_var.get()
        matrix = self.cam_to_xyz
        selection = self.selection

        def work(cancel):
            sample = image
            if selection is not None:
                bounds = pixel_bounds(selection, sample.shape[0], sample.shape[1])
                if bounds is None:
                    sample = sample[0:0]
                else:
                    x0, y0, x1, y1 = bounds
                    sample = sample[y0:y1, x0:x1]
            if cancel.is_set():
                return None
            if kind == "jpeg":
                return camera_histograms(np.asarray(sample))
            colored = linear_colorspace(sample, matrix, space)
            if cancel.is_set():
                return None
            return camera_histograms(display_codes(colored, space))

        def done(charts) -> None:
            if not self.views or self.views[self.index].key != kind:
                return
            self._charts = charts
            self._draw_mini()
            if self.histogram_window is not None:
                self.histogram_window.refresh()

        self._begin_job(work, done)

    def selection_label(self) -> str:
        if self.selection is None:
            return "Whole picture"
        height, width = self.display.shape[:2]
        bounds = pixel_bounds(self.selection, height, width)
        if bounds is None:
            return "Whole picture"
        return format_position(bounds)

    def _has_rgb_picture(self) -> bool:
        return bool(self._viewing_image() and (self._is_camera() or self._view_key() == "jpeg"))

    def _close_histogram(self) -> None:
        if self.histogram_window is not None:
            self.histogram_window.close()

    def _open_histogram(self) -> None:
        if not self._has_rgb_picture():
            return
        if self.histogram_window is not None:
            self.histogram_window.top.lift()
            self.histogram_window.refresh()
            return
        self.histogram_window = _HistogramWindow(self)

    def _refresh_histogram(self) -> None:
        self._request_histogram()

    def _draw_mini(self) -> None:
        self.mini.delete("all")
        charts = ()
        if self._has_rgb_picture():
            charts = self.current_histograms()
        counts = charts[0][1] if charts else np.zeros(256, dtype=np.int64)
        color = _bar_color(charts[0][0]) if charts else _bar_color("All")
        _draw_bars(self.mini, counts, color)

    def _refresh_info(self) -> None:
        if self.frame is None or self.path is None:
            _set_text(self.file_text, "")
            _set_text(self.raw_text, "")
            self.meta_table.delete(*self.meta_table.get_children())
            return
        _set_text(self.file_text, format_contents(self.contents))
        _set_text(self.raw_text, format_frame(self.frame))
        self._fill_metadata()

    def _fill_metadata(self) -> None:
        self.meta_table.delete(*self.meta_table.get_children())
        if self.frame is None or self.path is None:
            return
        if self._metadata_error:
            self.meta_table.insert("", tk.END, values=("", "ExifTool", self._metadata_error, ""))
            return
        query = self.meta_filter.get().casefold()
        for index, row in enumerate(self._metadata_rows or ()):
            fields = (row.identifier, row.description, row.value)
            if query and not any(query in field.casefold() for field in fields):
                continue
            vis = "Show" if len(row.value) > 400 else ""
            self.meta_table.insert(
                "",
                tk.END,
                iid=str(index),
                values=(row.identifier, row.description, metadata_cell(row.value), vis),
            )

    def _metadata_click(self, event) -> None:
        if self.meta_table.identify_column(event.x) != "#4":
            return
        iid = self.meta_table.identify_row(event.y)
        if not iid or self._metadata_rows is None:
            return
        row = self._metadata_rows[int(iid)]
        if len(row.value) <= 400:
            return
        self._open_metadata(row)

    def _open_metadata(self, row) -> None:
        if self.metadata_window is not None:
            self.metadata_window.destroy()
        top = tk.Toplevel(self.root)
        top.title(row.description or row.identifier)
        top.configure(bg=_BG)
        top.protocol("WM_DELETE_WINDOW", self._close_metadata)
        text = tk.Text(
            top,
            wrap=tk.WORD,
            bg="#252525",
            fg=_FG,
            insertbackground=_FG,
            highlightthickness=0,
            borderwidth=0,
        )
        scroll = ttk.Scrollbar(top, orient=tk.VERTICAL, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        text.insert("1.0", row.value)
        text.configure(state=tk.DISABLED)
        self.metadata_window = top
        self.metadata_text = text

    def _close_metadata(self) -> None:
        if self.metadata_window is not None:
            self.metadata_window.destroy()
            self.metadata_window = None


class _HistogramWindow:
    def __init__(self, viewer: _Viewer) -> None:
        self.viewer = viewer
        self.top = tk.Toplevel(viewer.root)
        self.top.title("Histogram")
        self.top.configure(bg=_BG)
        self.top.protocol("WM_DELETE_WINDOW", self.close)
        bar = ttk.Frame(self.top)
        bar.pack(fill=tk.X)
        ttk.Button(bar, text="Whole picture", command=viewer._clear_selection).pack(
            side=tk.LEFT, padx=4, pady=4
        )
        self.status = ttk.Label(bar, anchor="w")
        self.status.pack(side=tk.LEFT, padx=8)
        self.body = ttk.Frame(self.top)
        self.body.pack(fill=tk.BOTH, expand=True)
        self.refresh()

    def refresh(self) -> None:
        for child in self.body.winfo_children():
            child.destroy()
        charts = self.viewer.current_histograms()
        self.status.config(text=self.viewer.selection_label())
        if not charts:
            charts = tuple((name, np.zeros(256, dtype=np.int64)) for name in ("All", "Red", "Green", "Blue"))
        for title, counts in charts:
            ttk.Label(self.body, text=title, anchor="w").pack(fill=tk.X, padx=8)
            canvas = tk.Canvas(self.body, width=520, height=110, bg=_BG, highlightthickness=0)
            canvas.pack(padx=8, pady=(0, 8))
            _draw_bars(canvas, counts, _bar_color(title))

    def close(self) -> None:
        self.top.destroy()
        self.viewer.histogram_window = None


def _scroll_text(parent: tk.Misc) -> tk.Text:
    frame = ttk.Frame(parent)
    text = tk.Text(
        frame,
        wrap=tk.NONE,
        font="TkFixedFont",
        bg="#252525",
        fg=_FG,
        insertbackground=_FG,
        highlightthickness=0,
        borderwidth=0,
    )
    scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=text.yview)
    text.configure(yscrollcommand=scroll.set)
    text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scroll.pack(side=tk.RIGHT, fill=tk.Y)
    return text


def _unrotate_index(column: int, row: int, turns: int, width: int, height: int) -> tuple[int, int]:
    """Original column and row of a pixel in an image rotated clockwise."""
    turns %= 4
    if turns == 1:
        return row, height - 1 - column
    if turns == 2:
        return width - 1 - column, height - 1 - row
    if turns == 3:
        return width - 1 - row, column
    return column, row


def _unrotate_point(x: float, y: float, turns: int, width: int, height: int) -> tuple[float, float]:
    """Map a point in the clockwise-rotated image back to the original."""
    turns %= 4
    if turns == 1:
        return y, height - x
    if turns == 2:
        return width - x, height - y
    if turns == 3:
        return width - y, x
    return x, y


def _rotate_point(x: float, y: float, turns: int, width: int, height: int) -> tuple[float, float]:
    """Map a point in the original image into the clockwise-rotated image."""
    turns %= 4
    if turns == 1:
        return height - y, x
    if turns == 2:
        return width - x, height - y
    if turns == 3:
        return y, width - x
    return x, y


def _ab_same_place(previous: int | None, current: int | None, offset: tuple[float, float], scale: float):
    """Keep the same sensor area when the picture changes from one Bayer color to another."""

    def to_mosaic(index: int | None) -> tuple[tuple[float, float], float]:
        if index is None:
            return offset, scale
        ox, oy = index % 2, index // 2
        return (ox + 2 * offset[0], oy + 2 * offset[1]), scale / 2

    def from_mosaic(index: int | None, origin: tuple[float, float], mosaic_scale: float):
        if index is None:
            return origin, mosaic_scale
        ox, oy = index % 2, index // 2
        return ((origin[0] - ox) / 2, (origin[1] - oy) / 2), mosaic_scale * 2

    mosaic_offset, mosaic_scale = to_mosaic(previous)
    return from_mosaic(current, mosaic_offset, mosaic_scale)


def _intensity_tick(value: float) -> str:
    return str(int(round(value)))


def _ab_side_label(draw: ImageDraw.ImageDraw, text: str, start: int, end: int, side: str) -> None:
    """White caption on one side of the divider. It stays off the line."""
    if end - start < 8:
        return
    box = draw.textbbox((0, 0), text)
    width = box[2] - box[0]
    if width > end - start:
        return
    x = end - width if side == "left" else start
    y = 10
    draw.text((x + 1, y + 1), text, fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 255))


def _set_text(widget: tk.Text, value: str) -> None:
    widget.configure(state=tk.NORMAL)
    widget.delete("1.0", tk.END)
    widget.insert("1.0", value)
    widget.configure(state=tk.DISABLED)


def _matching_index(views: tuple[ImageView, ...], previous: ImageView, index: int) -> int:
    del index
    for candidate, view in enumerate(views):
        if view.key == previous.key:
            return candidate
    return 0


def _normalize(start: tuple[float, float], end: tuple[float, float]):
    x0, y0 = start
    x1, y1 = end
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _bar_color(title: str) -> str:
    if title.startswith("Red"):
        return "#c04040"
    if title.startswith("Blue"):
        return "#4060c0"
    if title == "All":
        return "#b0b0b0"
    return "#2e8b57"


def _draw_bars(canvas: tk.Canvas, counts: np.ndarray, color: str) -> None:
    width = max(int(canvas.cget("width")), 1)
    height = max(int(canvas.cget("height")), 1)
    peak = int(counts.max()) if counts.size else 1
    peak = max(peak, 1)
    count_n = max(int(counts.size), 1)
    for index, count in enumerate(counts):
        bar_height = int(float(count) / peak * (height - 8))
        x0 = index * width // count_n
        x1 = (index + 1) * width // count_n + 1
        canvas.create_rectangle(x0, height - bar_height, x1, height, fill=color, width=0)
