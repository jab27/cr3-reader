"""List the readable sections inside a Canon CR3 container."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

_CANON_META = bytes.fromhex("85c0b687820f11e08111f4ce462b6a48")
_XMP = bytes.fromhex("be7acfcb97a942e89c71999491e3afac")
_PREVIEW = bytes.fromhex("eaf42b5e1c984b88b9fbb7dc406e4d16")

_CHILD_SUMMARY = {
    "CNCV": "Canon version of the metadata container.",
    "CCTP": "Canon details about the exposure.",
    "CTBO": "Where the file's tracks start.",
    "CMT1": "Exif information.",
    "CMT2": "The camera's own notes.",
    "CMT3": "Extended Canon metadata.",
    "CMT4": "Further Canon metadata.",
    "THMB": "JPEG thumbnail.",
}


@dataclass(frozen=True)
class ContentItem:
    """One section of a CR3 file that is useful to look at."""

    name: str
    size: int
    summary: str
    image: bytes | None = None
    width: int | None = None
    height: int | None = None


def has_dual_raw(path: str | Path) -> bool:
    """True when the CR3 ``moov`` box lists CRX_DUAL as track 5."""
    file_path = Path(path)
    with file_path.open("rb") as handle:
        while True:
            header = handle.read(8)
            if len(header) < 8:
                return False
            size = int.from_bytes(header[:4], "big")
            name = header[4:8]
            if size == 1:
                extra = handle.read(8)
                if len(extra) < 8:
                    return False
                size = int.from_bytes(extra, "big")
                payload = size - 16
            elif size == 0:
                payload = -1
            else:
                payload = size - 8
            if payload < 0:
                return False
            if name == b"moov":
                data = handle.read(payload)
                return _moov_has_dual(data)
            handle.seek(payload, 1)


def _moov_has_dual(data: bytes) -> bool:
    start = 0
    while True:
        index = data.find(b"CCDT", start)
        if index < 0 or index + 20 > len(data):
            return False
        track = int.from_bytes(data[index + 16 : index + 20], "big")
        if track == 5:
            return True
        start = index + 4


def read_contents(path: str | Path) -> tuple[ContentItem, ...]:
    """Return the file-type, metadata, previews, and raw-data sections."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    data = file_path.read_bytes()
    items: list[ContentItem] = []
    for offset, name, header, size in _boxes(data, 0, len(data)):
        payload = offset + header
        if name == "ftyp":
            brand = data[payload : payload + 4].decode("latin1").strip()
            items.append(ContentItem(name, size, f"File type. Canon CR3 ({brand})."))
        elif name == "moov":
            children = list(_boxes(data, payload, offset + size))
            tracks = sum(1 for _, child, _, _ in children if child == "trak")
            items.append(ContentItem(name, size, f"Overview of {tracks} tracks."))
            for child_offset, child_name, child_header, child_size in children:
                if child_name != "uuid":
                    continue
                kind = data[child_offset + child_header : child_offset + child_header + 16]
                if kind == _CANON_META:
                    body = child_offset + child_header + 16
                    items.extend(_canon_children(data, body, child_offset + child_size))
        elif name == "uuid":
            kind = data[payload : payload + 16]
            body = payload + 16
            if kind == _CANON_META:
                items.append(ContentItem(name, size, "Canon's metadata and thumbnail."))
                items.extend(_canon_children(data, body, offset + size))
            elif kind == _XMP:
                items.append(ContentItem(name, size, "XMP text with picture information."))
            elif kind == _PREVIEW:
                image = _first_jpeg(data, body, offset + size)
                items.append(_with_image("uuid", size, "Medium JPEG preview.", image))
            else:
                items.append(ContentItem(name, size, "Unknown UUID section."))
        elif name == "free":
            items.append(ContentItem(name, size, "Padding."))
        elif name == "mdat":
            image = _first_jpeg(data, payload, offset + size)
            items.append(_with_image(name, size, "Large developed JPEG and the compressed sensor.", image))
        else:
            items.append(ContentItem(name, size, "Section of the CR3 container."))
    return tuple(items)


def format_contents(items: tuple[ContentItem, ...]) -> str:
    """Render the section list for the terminal."""
    lines = ["contents:"]
    for item in items:
        summary = item.summary.removesuffix(".")
        if item.width is not None and item.height is not None:
            summary = f"{summary}, {item.width} x {item.height}"
        lines.append(f"  {item.name:<4} {item.size:>10}  {summary}.")
    return "\n".join(lines)


def _canon_children(data: bytes, start: int, end: int) -> list[ContentItem]:
    items: list[ContentItem] = []
    for offset, name, header, size in _boxes(data, start, end):
        summary = _CHILD_SUMMARY.get(name)
        if summary is None:
            continue
        image = _first_jpeg(data, offset + header, offset + size) if name == "THMB" else None
        items.append(_with_image(name, size, summary, image))
    return items


def _with_image(name: str, size: int, summary: str, image: tuple[bytes, int, int] | None) -> ContentItem:
    if image is None:
        return ContentItem(name, size, summary)
    blob, width, height = image
    return ContentItem(name, size, summary, blob, width, height)


def _boxes(data: bytes, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size = int.from_bytes(data[pos : pos + 4], "big")
        name = data[pos + 4 : pos + 8].decode("latin1")
        header = 8
        if size == 1 and pos + 16 <= end:
            size = int.from_bytes(data[pos + 8 : pos + 16], "big")
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            break
        yield pos, name, header, size
        pos += size


def _first_jpeg(data: bytes, start: int, end: int) -> tuple[bytes, int, int] | None:
    marker = data.find(b"\xff\xd8\xff", start, end)
    if marker < 0:
        return None
    stop = data.find(b"\xff\xd9", marker + 3, end)
    if stop < 0:
        return None
    blob = data[marker : stop + 2]
    dimensions = _jpeg_size(blob)
    if dimensions is None:
        return None
    return blob, dimensions[0], dimensions[1]


def _jpeg_size(blob: bytes) -> tuple[int, int] | None:
    index = 2
    while index + 8 < len(blob):
        if blob[index] != 0xFF:
            index += 1
            continue
        marker = blob[index + 1]
        if marker in (0xD8, 0xD9):
            index += 2
            continue
        if index + 4 > len(blob):
            return None
        segment = int.from_bytes(blob[index + 2 : index + 4], "big")
        if marker in (0xC0, 0xC1, 0xC2) and index + 9 < len(blob):
            height = int.from_bytes(blob[index + 5 : index + 7], "big")
            width = int.from_bytes(blob[index + 7 : index + 9], "big")
            return width, height
        index += 2 + segment
    return None
