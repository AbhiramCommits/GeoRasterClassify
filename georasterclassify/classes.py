"""Land-surface class scheme shared by synthesis, training, evaluation, and export.

Class id 0 is reserved for "no data" in label rasters; predicted rasters use 255 as
their nodata value while still writing the five class colours below into the GeoTIFF
colour table.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LandClass:
    """A single land-surface class definition."""

    id: int
    name: str
    color: tuple[int, int, int]


CLASSES: tuple[LandClass, ...] = (
    LandClass(1, "water", (31, 119, 180)),
    LandClass(2, "vegetation", (44, 160, 44)),
    LandClass(3, "bare_earth", (196, 156, 100)),
    LandClass(4, "built_up", (214, 39, 40)),
    LandClass(5, "haul_road", (255, 127, 14)),
)

CLASS_IDS: tuple[int, ...] = tuple(c.id for c in CLASSES)
CLASS_NAMES: tuple[str, ...] = tuple(c.name for c in CLASSES)
N_CLASSES: int = len(CLASSES)
LABEL_NODATA: int = 0
PREDICTION_NODATA: int = 255

CLASS_BY_ID: dict[int, LandClass] = {c.id: c for c in CLASSES}
CLASS_BY_NAME: dict[str, LandClass] = {c.name: c for c in CLASSES}

# Matplotlib-compatible colours normalised to 0-1 for plotting.
CLASS_COLORS: dict[int, tuple[float, float, float]] = {
    c.id: tuple(channel / 255.0 for channel in c.color) for c in CLASSES
}


def color_table() -> dict[int, tuple[int, int, int, int]]:
    """Return a GDAL colour table mapping class ids to RGBA tuples."""

    return {c.id: (*c.color, 255) for c in CLASSES}


def class_name(class_id: int) -> str:
    """Return the human-readable name for a class id (``nodata`` if unknown)."""

    entry = CLASS_BY_ID.get(int(class_id))
    return entry.name if entry is not None else "nodata"
