"""Print Bayer metadata from a Canon CR3 file, and optionally save the array."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cr3read.container import format_contents, read_contents
from cr3read.load import RawFrame, load_cr3
from cr3read.show import show_planes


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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Læs synlige Bayer-pixels fra en Canon CR3-fil."
    )
    parser.add_argument("path", type=Path, help="Sti til en .CR3-fil")
    parser.add_argument("--npy", type=Path, help="Gem Bayer-arrayet som .npy")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Vis de fire farveudsnit i et vindue",
    )
    args = parser.parse_args(argv)

    frame = load_cr3(args.path)
    contents = read_contents(args.path)
    print(format_frame(frame))
    print()
    print(format_contents(contents))
    if args.npy is not None:
        np.save(args.npy, frame.bayer)
    if args.show:
        show_planes(frame, args.path.name, contents)


if __name__ == "__main__":
    main()
