"""Open the CR3 viewer."""

from __future__ import annotations

import argparse
from pathlib import Path

from cr3read.container import read_contents
from cr3read.load import load_cr3
from cr3read.show import show_browser, show_images


def main(argv: list[str] | None = None, pick_path=None) -> None:
    parser = argparse.ArgumentParser(description="Open a Canon CR3 file.")
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Path to a .CR3 file. Without one, the window opens on the folder browser.",
    )
    args = parser.parse_args(argv)

    path = args.path
    if path is None:
        if pick_path is None:
            show_browser()
            return
        chosen = pick_path()
        if not chosen:
            return
        path = Path(chosen)

    show_images(path, load_cr3(path), read_contents(path), pick_path=pick_path)


if __name__ == "__main__":
    main()
