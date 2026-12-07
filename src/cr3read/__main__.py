"""Print Bayer metadata from a Canon CR3 file, and optionally save the array."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cr3read.container import has_dual_raw, read_contents
from cr3read.info import console_report
from cr3read.load import load_cr3
from cr3read.show import show_browser, show_images


def main(argv: list[str] | None = None, pick_path=None) -> None:
    parser = argparse.ArgumentParser(
        description="Læs synlige Bayer-pixels fra en Canon CR3-fil."
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Sti til en .CR3-fil. Udelades den, åbnes visningen med filnavigation.",
    )
    parser.add_argument("--npy", type=Path, help="Gem Bayer-arrayet som .npy")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Vis billederne i et vindue",
    )
    parser.add_argument(
        "--dual",
        action="store_true",
        help="Åbn på Bayer-Dual, når filen har et CRX_DUAL-spor.",
    )
    args = parser.parse_args(argv)
    if args.npy is not None and args.path is None:
        parser.error("--npy kræver en sti")

    path = args.path
    show = args.show
    if path is None:
        if pick_path is None:
            show_browser(prefer_dual=args.dual)
            return
        chosen = pick_path()
        if not chosen:
            return
        path = Path(chosen)
        show = True

    if args.dual and not has_dual_raw(path):
        parser.error("Filen har ikke et CRX_DUAL-spor.")
    frame = load_cr3(path)
    contents = read_contents(path)
    if args.npy is not None:
        np.save(args.npy, frame.bayer)
    if show:
        show_images(path, frame, contents, pick_path=pick_path, prefer_dual=args.dual)
        return
    print(console_report(frame, contents))


if __name__ == "__main__":
    main()
