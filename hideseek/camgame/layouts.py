"""Floor plans of the camera game (docs/CAMGAME.md). Pure NumPy + standard library.

A layout is a square arena of half-width ``half`` (m) with solid perimeter slabs just outside it and a list
of axis-aligned interior wall rectangles ``(x0, y0, x1, y1)`` in metres, each with its own colour. Movement,
collision, the cameras, the hidden labels and the belief grid all read the same rectangles.

* ``D``: the env-v3 pillars hall (15 x 15 m, six 1.5 m pillars), used until 2026-12-06 23:10.
* ``H``: the hallway map (20 x 20 m), decided 2026-12-06: a 2.5 m ring corridor, a 2.5 m central cross of
  corridors, and four 6 m rooms with two 2 m doors each (different sides per room), plus two free-standing
  blocks inside rooms. L-turns at the ring corners, T-junctions where the cross meets the ring and at every
  door, a 4-way crossing in the middle, and loops through the rooms.

Room walls are tinted per room (muted colours) so people can tell rooms apart; saturated red and blue stay
reserved for the two players.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from hideseek.env import constants as LC

Rect = tuple[float, float, float, float]
RGB = tuple[float, float, float]

PERIMETER_THICKNESS = 1.0  # m, perimeter slabs placed just outside the arena
PERIMETER_COLORS: tuple[RGB, ...] = (  # west, east, south, north
    (0.74, 0.74, 0.70), (0.62, 0.70, 0.66), (0.70, 0.66, 0.60), (0.68, 0.66, 0.72),
)
SAND: RGB = (0.80, 0.69, 0.50)


@dataclass(frozen=True)
class Layout:
    """A floor plan.

    Attributes:
        name: layout id.
        half: arena half-width (m); the arena is [-half, half]^2.
        interior: interior wall rectangles (m).
        interior_colors: base colour of each interior rectangle.
        walls / walls_array: interior + perimeter rectangles (the collision and ray-casting list).
        colors: ``float64[W, 3]`` base colour of every rectangle in ``walls``.
    """

    name: str
    half: float
    interior: tuple[Rect, ...]
    interior_colors: tuple[RGB, ...]
    walls: tuple[Rect, ...] = field(init=False)
    walls_array: np.ndarray = field(init=False, repr=False)
    colors: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        h, t = self.half, PERIMETER_THICKNESS
        perim = ((-h - t, -h - t, -h, h + t), (h, -h - t, h + t, h + t), (-h - t, -h - t, h + t, -h), (-h - t, h, h + t, h + t))
        walls = tuple(tuple(float(v) for v in r) for r in self.interior) + perim
        arr = np.array(walls, dtype=np.float64)
        arr.setflags(write=False)
        cols = np.array(list(self.interior_colors) + list(PERIMETER_COLORS), dtype=np.float64)
        cols.setflags(write=False)
        assert len(self.interior_colors) == len(self.interior)
        object.__setattr__(self, "walls", walls)
        object.__setattr__(self, "walls_array", arr)
        object.__setattr__(self, "colors", cols)

    @property
    def size(self) -> float:
        return 2.0 * self.half

    def clearance(self, x: float, y: float) -> float:
        """Distance (m) from (x, y) to the nearest wall, perimeter included."""
        a = self.walls_array
        dx = np.maximum(np.maximum(a[:, 0] - x, 0.0), x - a[:, 2])
        dy = np.maximum(np.maximum(a[:, 1] - y, 0.0), y - a[:, 3])
        return float(np.hypot(dx, dy).min())


def _room(x0: float, y0: float, x1: float, y1: float, doors: dict[str, tuple[float, float]], t: float = 0.3) -> list[Rect]:
    """Walls (thickness ``t``, inside the room's outline) of a rectangular room; ``doors[side] = (a, b)`` leaves a
    gap from a to b along that side (``side`` in W, E, S, N)."""
    rects: list[Rect] = []

    def side(fixed_lo: float, fixed_hi: float, lo: float, hi: float, vertical: bool, gap: tuple[float, float] | None) -> None:
        spans = [(lo, hi)] if gap is None else [(lo, gap[0]), (gap[1], hi)]
        for a, b in spans:
            if b - a > 1e-9:
                rects.append((fixed_lo, a, fixed_hi, b) if vertical else (a, fixed_lo, b, fixed_hi))

    side(x0, x0 + t, y0, y1, True, doors.get("W"))
    side(x1 - t, x1, y0, y1, True, doors.get("E"))
    side(y0, y0 + t, x0, x1, False, doors.get("S"))
    side(y1 - t, y1, x0, x1, False, doors.get("N"))
    return rects


def _hallways() -> Layout:
    rooms = [
        # (outline, doors, tint)
        ((1.25, 1.25, 7.5, 7.5), {"S": (3.4, 5.4), "E": (4.0, 6.0)}, SAND),                          # NE
        ((-7.5, 1.25, -1.25, 7.5), {"W": (2.5, 4.5), "N": (-5.5, -3.5)}, (0.63, 0.71, 0.60)),        # NW, sage
        ((-7.5, -7.5, -1.25, -1.25), {"E": (-6.0, -4.0), "S": (-6.0, -4.0)}, (0.76, 0.61, 0.53)),    # SW, clay
        ((1.25, -7.5, 7.5, -1.25), {"N": (2.5, 4.5), "W": (-4.5, -2.5)}, (0.62, 0.65, 0.73)),        # SE, slate
    ]
    interior: list[Rect] = []
    colors: list[RGB] = []
    for outline, doors, tint in rooms:
        rs = _room(*outline, doors)
        interior += rs
        colors += [tint] * len(rs)
    blocks = [((3.8, 3.8, 5.0, 5.0), SAND), ((3.9, -5.1, 5.1, -3.9), (0.62, 0.65, 0.73))]  # a block in NE and in SE
    for r, c in blocks:
        interior.append(r)
        colors.append(c)
    return Layout("H", 10.0, tuple(interior), tuple(colors))


def _pillars() -> Layout:
    walls = tuple(tuple(float(v) for v in r) for r in LC.PRESET_WALLS["D"])
    return Layout("D", LC.ARENA_HALF, walls, (SAND,) * len(walls))


def _generated(seed: int, open10: int = 0) -> Layout:
    from hideseek.camgame import mapgen

    pieces = mapgen.walls(mapgen.generate(seed, open10 / 10.0))
    name = f"G{seed}" if open10 == 0 else f"G{seed}o{open10}"
    return Layout(name, -mapgen.ORIGIN, tuple(r for r, _ in pieces), tuple(c for _, c in pieces))


@lru_cache(maxsize=None)
def get_layout(name: str) -> Layout:
    """The (cached, immutable) layout called ``name``: ``D``, ``H`` or ``G<seed>`` (generated, mapgen.py)."""
    builders = {"D": _pillars, "H": _hallways}
    if name in builders:
        return builders[name]()
    import re

    m = re.fullmatch(r"G(\d+)(?:o(\d+))?", name)
    if m:
        return _generated(int(m.group(1)), int(m.group(2) or 0))
    raise KeyError(f"unknown layout {name!r}; expected D, H, G<seed> or G<seed>o<openness x 10>")
