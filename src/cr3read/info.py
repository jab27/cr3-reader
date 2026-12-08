"""File overview, raw-sensor text, and the metadata table."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from cr3read.container import format_contents
from cr3read.load import RawFrame

_EXIFTOOL = Path(r"C:\Program Files\exif-tool\exiftool.exe")
_SKIP_GROUPS = {"File", "System", "ExifTool"}
_VALUE_LIMIT = 400


@dataclass(frozen=True)
class MetadataRow:
    """One metadata field: where it lives, what it means, and its value."""

    identifier: str
    description: str
    value: str


def format_frame(frame: RawFrame) -> str:
    """Sensor facts that used to be printed in the terminal."""
    height, width = frame.bayer.shape
    return "\n".join(
        [
            f"shape: {height} x {width}",
            f"dtype: {frame.bayer.dtype}",
            f"min: {int(frame.bayer.min())}",
            f"max: {int(frame.bayer.max())}",
            f"pattern: {frame.pattern}",
            f"channel order: {frame.channel_order}",
            f"black level: {frame.black_level}",
            f"white level: {frame.white_level}",
            f"white balance: {frame.white_balance}",
        ]
    )


def console_report(frame: RawFrame, contents) -> str:
    """The short text still printed when no viewer is opened."""
    return f"{format_frame(frame)}\n\n{format_contents(contents)}"


def read_metadata(path: str | Path) -> tuple[MetadataRow, ...]:
    """Tag descriptions and decoded values from ExifTool."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    if not _EXIFTOOL.is_file():
        raise FileNotFoundError(_EXIFTOOL)
    completed = subprocess.run(
        [str(_EXIFTOOL), "-j", "-l", "-G1", "-m", str(file_path)],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(message or "ExifTool failed")
    payload = json.loads(completed.stdout.decode("utf-8"))
    if not payload:
        return ()
    rows: list[MetadataRow] = []
    for key, body in payload[0].items():
        if key == "SourceFile" or not isinstance(body, dict):
            continue
        group, _, name = key.partition(":")
        if group in _SKIP_GROUPS:
            continue
        description = str(body.get("desc") or name)
        rows.append(MetadataRow(key, description, _metadata_value(body.get("val", ""))))
    return tuple(rows)


def _metadata_value(value) -> str:
    if isinstance(value, list):
        text = "; ".join(str(item) for item in value)
    elif isinstance(value, float):
        text = str(value)
    else:
        text = str(value)
    return " ".join(text.split())


def metadata_cell(value: str) -> str:
    """The table text for a metadata value. Long values keep a Show button."""
    if len(value) > _VALUE_LIMIT:
        return value[:_VALUE_LIMIT] + "…"
    return value
