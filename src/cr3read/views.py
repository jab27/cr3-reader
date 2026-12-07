"""The pictures a CR3 file can show, in the order the window lists them."""

from __future__ import annotations

from dataclasses import dataclass

from cr3read.container import ContentItem


@dataclass(frozen=True)
class ImageView:
    """One button in the viewer.

    ``key`` is ``raw``, ``camera``, or ``jpeg``. JPEG views carry the encoded
    bytes and the size printed under the picture.
    """

    key: str
    label: str
    jpeg: bytes | None = None
    width: int | None = None
    height: int | None = None


_JPEG_LABEL = {
    "THMB": "JPEG Mini",
    "mdat": "JPEG Fuld",
}


def image_views(contents: tuple[ContentItem, ...], dual: bool = False) -> tuple[ImageView, ...]:
    """Bayer data, the color image built from it, then each embedded JPEG.

    ``dual`` adds the CRX_DUAL mosaic and its developed picture after the main pair.
    """
    views = [
        ImageView("raw", "Bayer-Data"),
        ImageView("camera", "RAW"),
    ]
    if dual:
        views.extend(
            [
                ImageView("raw-dual", "Bayer-Dual"),
                ImageView("camera-dual", "RAW-Dual"),
            ]
        )
    for item in contents:
        if item.image is None:
            continue
        label = _JPEG_LABEL.get(item.name, "JPEG Mellem")
        views.append(ImageView("jpeg", label, item.image, item.width, item.height))
    return tuple(views)
