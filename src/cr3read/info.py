"""File overview, raw-sensor text, and the metadata table."""

from __future__ import annotations

import re
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from cr3read.container import _CANON_META, _XMP, _boxes, format_contents
from cr3read.load import RawFrame

_TIFF_DESCRIPTION = {
    256: "Bredde",
    257: "Højde",
    258: "Bit pr. kanal",
    259: "Komprimering",
    271: "Producent",
    272: "Kameramodel",
    274: "Retning",
    282: "Vandret opløsning",
    283: "Lodret opløsning",
    296: "Opløsningsenhed",
    305: "Program",
    306: "Tidspunkt",
    315: "Fotograf",
    33432: "Ophavsret",
    33434: "Lukkertid",
    33437: "Blænde",
    34850: "Eksponeringsprogram",
    34855: "ISO",
    34864: "Følsomhedstype",
    34866: "Anbefalet ISO",
    36864: "EXIF-version",
    36867: "Optagelsestid",
    36868: "Digitaliseringstid",
    37121: "Komponenter",
    37377: "Lukkertid, APEX",
    37378: "Blænde, APEX",
    37380: "Eksponeringskompensation",
    37381: "Største blænde",
    37383: "Lysmåling",
    37385: "Blitz",
    37386: "Brændvidde",
    37500: "Canon-notat",
    40960: "FlashPix-version",
    40961: "Farverum",
    40962: "Billedbredde",
    40963: "Billedhøjde",
    41486: "Sensoropløsning vandret",
    41487: "Sensoropløsning lodret",
    41488: "Sensoropløsningsenhed",
    41985: "Brugerbehandling",
    41986: "Eksponeringstilstand",
    41987: "Hvidbalance",
    41988: "Digital zoom",
    41989: "Brændvidde i 35 mm",
    41990: "Motivtype",
    41991: "Forstærkning",
    41992: "Kontrast",
    41993: "Mætning",
    41994: "Skarphed",
    42016: "Billed-id",
    42033: "Kameraserienummer",
    42034: "Objektivområde",
    42036: "Objektiv",
    42037: "Objektivserienummer",
    41728: "Filkilde",
    41729: "Motivkategori",
    42240: "Gamma",
    36880: "Tidsforskydning",
    36881: "Tidsforskydning ved optagelse",
    36882: "Tidsforskydning ved digitalisering",
    37510: "Brugerkommentar",
    37520: "Sekundbrøk",
    37521: "Sekundbrøk ved optagelse",
    37522: "Sekundbrøk ved digitalisering",
    42032: "Ejernavn",
}

# Canon maker-note tags, named from the ExifTool field list for these CR3 files.
_CANON_DESCRIPTION = {
    1: "Kameraindstillinger",
    2: "Brændvidde",
    3: "Blitzoplysninger",
    4: "Optagelsesoplysninger",
    6: "Billedtype",
    7: "Firmware",
    9: "Ejernavn",
    16: "Kameramodel-id",
    19: "Miniatureområde",
    38: "Fokusoplysninger",
    40: "Billed-id",
    149: "Objektiv",
    150: "Internt serienummer",
    151: "Støvfjernelse",
    152: "Beskæring",
    154: "Billedmål",
    160: "Tonekurve",
    170: "Målt RGGB",
    224: "Sensoroplysninger",
}

_XMP_DESCRIPTION = {
    "dc:title": "Titel",
    "dc:description": "Beskrivelse",
    "dc:creator": "Ophav",
    "dc:rights": "Rettigheder",
    "xmp:CreateDate": "Oprettet",
    "xmp:ModifyDate": "Ændret",
    "xmp:CreatorTool": "Program",
    "xmp:MetadataDate": "Metadata ændret",
    "tiff:Make": "Producent",
    "tiff:Model": "Kameramodel",
    "tiff:Orientation": "Retning",
    "exif:ExposureTime": "Lukkertid",
    "exif:FNumber": "Blænde",
    "exif:ISOSpeedRatings": "ISO",
    "exif:FocalLength": "Brændvidde",
    "exif:DateTimeOriginal": "Optagelsestid",
    "exif:DateTimeDigitized": "Digitaliseringstid",
    "aux:Lens": "Objektiv",
    "aux:SerialNumber": "Kameraserienummer",
    "photoshop:DateCreated": "Oprettet",
    "crs:Version": "Programversion",
}

_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 10: 8}
_CANON_BOXES = {"CMT3", "CMT4"}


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


def console_report(frame: RawFrame, contents) -> str:
    """The short text still printed when no viewer is opened."""
    return f"{format_frame(frame)}\n\n{format_contents(contents)}"


def read_metadata(path: str | Path) -> tuple[MetadataRow, ...]:
    """TIFF tags in CMT1–CMT4 and the XMP properties stored in the file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    data = file_path.read_bytes()
    rows: list[MetadataRow] = []
    for name, blob in _tiff_blobs(data):
        for tag, typ, count, inline, endian in _tiff_entries(blob):
            rows.append(
                MetadataRow(
                    f"{name}:{tag}",
                    _tiff_description(name, tag),
                    _tiff_value(blob, endian, typ, count, inline),
                )
            )
    xmp = _xmp_text(data)
    if xmp:
        rows.extend(_xmp_rows(xmp))
    return tuple(rows)


def _tiff_description(box: str, tag: int) -> str:
    if box in _CANON_BOXES:
        return _CANON_DESCRIPTION.get(tag, "Canon-felt")
    return _TIFF_DESCRIPTION.get(tag, "EXIF-felt")


def _tiff_blobs(data: bytes) -> list[tuple[str, bytes]]:
    found: list[tuple[str, bytes]] = []

    def walk(start: int, end: int) -> None:
        for offset, name, header, size in _boxes(data, start, end):
            payload = offset + header
            if name == "moov":
                walk(payload, offset + size)
            elif name == "uuid" and data[payload : payload + 16] == _CANON_META:
                walk(payload + 16, offset + size)
            elif name in ("CMT1", "CMT2", "CMT3", "CMT4"):
                found.append((name, data[payload : offset + size]))

    walk(0, len(data))
    return found


def _xmp_text(data: bytes) -> str | None:
    def walk(start: int, end: int) -> str | None:
        for offset, name, header, size in _boxes(data, start, end):
            payload = offset + header
            if name == "moov":
                text = walk(payload, offset + size)
                if text is not None:
                    return text
            elif name == "uuid" and data[payload : payload + 16] == _XMP:
                return data[payload + 16 : offset + size].decode("utf-8", errors="replace")
        return None

    return walk(0, len(data))


def _tiff_entries(blob: bytes):
    if len(blob) < 8 or blob[:2] not in (b"II", b"MM"):
        return
    endian = "<" if blob[:2] == b"II" else ">"
    offset = struct.unpack_from(endian + "I", blob, 4)[0]
    seen: set[int] = set()
    while offset and offset not in seen and offset + 2 <= len(blob):
        seen.add(offset)
        count = struct.unpack_from(endian + "H", blob, offset)[0]
        pos = offset + 2
        for _ in range(count):
            if pos + 12 > len(blob):
                return
            tag, typ, number, inline = struct.unpack_from(endian + "HHII", blob, pos)
            yield tag, typ, number, inline, endian
            pos += 12
        offset = struct.unpack_from(endian + "I", blob, pos)[0] if pos + 4 <= len(blob) else 0


def _tiff_value(blob: bytes, endian: str, typ: int, count: int, inline: int) -> str:
    if typ == 7 and count > 64:
        return f"{count} byte"
    raw = _payload(blob, endian, typ, count, inline)
    if typ == 2:
        return raw.split(b"\x00", 1)[0].decode("latin1", errors="replace").strip()
    if typ == 7:
        if raw and all(32 <= byte < 127 for byte in raw):
            return raw.decode("ascii")
        return raw.hex() if raw else f"{count} byte"
    if typ not in (1, 3, 4, 5, 10) or not raw:
        return f"{count} byte" if count else ""
    if count > 16:
        return f"{count} værdier"
    return _format_numbers(raw, endian, typ, count)


def _payload(blob: bytes, endian: str, typ: int, count: int, inline: int) -> bytes:
    size = _TYPE_SIZE.get(typ)
    if size is None or count <= 0:
        return b""
    total = size * count
    if total <= 4:
        return struct.pack(endian + "I", inline)[:total]
    if inline < 0 or inline + total > len(blob):
        return b""
    return blob[inline : inline + total]


def _format_numbers(raw: bytes, endian: str, typ: int, count: int) -> str:
    if typ == 1:
        values = [str(byte) for byte in raw[:count]]
    elif typ == 3:
        values = [str(number) for number in struct.unpack_from(endian + f"{count}H", raw)]
    elif typ == 4:
        values = [str(number) for number in struct.unpack_from(endian + f"{count}I", raw)]
    elif typ in (5, 10):
        kind = "I" if typ == 5 else "i"
        parts = struct.unpack_from(endian + f"{count * 2}{kind}", raw)
        values = [_ratio(parts[index], parts[index + 1]) for index in range(0, len(parts), 2)]
    else:
        return ""
    return ", ".join(values)


def _ratio(numerator: int, denominator: int) -> str:
    if denominator == 1:
        return str(numerator)
    if denominator == 0:
        return "0"
    return f"{numerator}/{denominator}"


def _xmp_rows(text: str) -> list[MetadataRow]:
    start = text.find("<x:xmpmeta")
    stop = text.rfind("</x:xmpmeta>")
    if start < 0 or stop < 0:
        return []
    try:
        root = ET.fromstring(text[start : stop + len("</x:xmpmeta>")])
    except ET.ParseError:
        return []
    prefixes = {uri: prefix for prefix, uri in _namespaces(text)}
    rows: list[MetadataRow] = []

    def qname(clark: str) -> str:
        if clark.startswith("{") and "}" in clark:
            uri, local = clark[1:].split("}", 1)
            return f"{prefixes.get(uri, 'xmp')}:{local}"
        return clark

    def add(identifier: str, value: str) -> None:
        cleaned = " ".join(value.split())
        if not cleaned or identifier.endswith(":about"):
            return
        if len(cleaned) > 400:
            cleaned = cleaned[:400] + "…"
        rows.append(MetadataRow(identifier, _XMP_DESCRIPTION.get(identifier, "XMP-felt"), cleaned))

    def walk(element: ET.Element) -> None:
        children = list(element)
        texts = [(child.text or "").strip() for child in children]
        if children and all(qname(child.tag).endswith(":li") for child in children):
            add(qname(element.tag), "; ".join(text for text in texts if text))
        else:
            own = (element.text or "").strip()
            if own and not children:
                add(qname(element.tag), own)
            for child in children:
                walk(child)
        for key, value in element.attrib.items():
            if key.startswith("xmlns") or key.endswith("}about"):
                continue
            add(qname(key), value)

    walk(root)
    return rows


def _namespaces(text: str) -> list[tuple[str, str]]:
    return re.findall(r'xmlns:([A-Za-z0-9]+)="([^"]+)"', text)
