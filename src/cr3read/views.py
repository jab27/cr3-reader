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


def image_views(contents: tuple[ContentItem, ...]) -> tuple[ImageView, ...]:
    """Raw sensor, the color image built from it, then each embedded JPEG."""
    views = [
        ImageView("raw", "Rå sensor"),
        ImageView("camera", "Fra råfilen"),
    ]
    for item in contents:
        if item.image is None:
            continue
        views.append(
            ImageView(
                "jpeg",
                item.summary.removesuffix("."),
                item.image,
                item.width,
                item.height,
            )
        )
    return tuple(views)
