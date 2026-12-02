"""Print Bayer metadata from a Canon CR3 file, and optionally save the array."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cr3read.container import format_contents, read_contents
from cr3read.load import RawFrame, load_cr3
from cr3read.show import ask_cr3_path, show_images


def format_frame(frame: RawFrame) -> str:
    height, width = frame.bayer.shape
    return "\n".join(
        [
            f"form: {height} x {width}",
            f"dtype: {frame.bayer.dtype}",
            f"min: {int(frame.bayer.min())}",
            f"max: {int(frame.bayer.max())}",
            f"mønster: {frame.pattern}",
            f"kanalrækkefølge: {frame.channel_order}",
            f"sortniveau: {frame.black_level}",
            f"hvidniveau: {frame.white_level}",
            f"hvidbalance: {frame.white_balance}",
        ]
    )


def main(argv: list[str] | None = None, pick_path=None) -> None:
    parser = argparse.ArgumentParser(
        description="Læs synlige Bayer-pixels fra en Canon CR3-fil."
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Sti til en .CR3-fil. Udelades den, åbnes en filvælger.",
    )
    parser.add_argument("--npy", type=Path, help="Gem Bayer-arrayet som .npy")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Vis billederne i et vindue",
    )
    args = parser.parse_args(argv)
    if args.npy is not None and args.path is None:
        parser.error("--npy kræver en sti")

    path = args.path
    show = args.show
    if path is None:
        chosen = (pick_path or ask_cr3_path)()
        if not chosen:
            return
        path = Path(chosen)
        show = True

    frame = load_cr3(path)
    contents = read_contents(path)
    _report(path, frame, contents)
    if args.npy is not None:
        np.save(args.npy, frame.bayer)
    if show:
        show_images(path, frame, contents, pick_path=pick_path, on_loaded=_report)


def _report(path: Path, frame: RawFrame, contents) -> None:
    print(format_frame(frame))
    print()
    print(format_contents(contents))


if __name__ == "__main__":
    main()
