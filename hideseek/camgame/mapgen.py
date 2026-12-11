"""Procedural hide-and-seek maps (docs/CAMGAME.md, "Maps"). Pure NumPy + standard library.

A map is built on a 10 x 10 grid of 2.4 m macro cells inside the shared 24 x 24 m canvas, following a few
level-design rules for chase games:

1. **Irregular outline.** Rectangles are cut from the edges and corners (L, T, plus and notched shapes), so
   the play area is rarely a square and has no single long perimeter loop.
2. **Rooms.** Two to four rooms of 2 x 2 to 3 x 3 cells; each gets at least two doors, so a room is a place
   to break line of sight, not a trap.
3. **Maze corridors.** The remaining cells form a randomised spanning tree (corridors one cell wide, 2.1 m
   clear), so corridors turn often and long sightlines are rare.
4. **Braiding.** Most dead ends are opened into a neighbour and a share of extra walls are removed, creating
   loops a Hider can circle (the core of a chase); a few dead ends stay as risky hiding spots. Openings that
   would merge four corridor cells into an open plaza are skipped.
5. **Door styles** between rooms and corridors: archway (full 2.4 m opening), wide door (1.6 m), narrow door
   (1.4 m), offset door (1.4 m at one end) and split doorway (a post leaving a 1.4 m passage and a 0.7 m slit
   that is too narrow for a body but can be seen through). Narrow doors are choke points a pursuer must
   commit to; slits give sightlines without passage. Every passable gap is >= 1.4 m so the bots' 0.5 m
   planning grid always finds it.
6. **Cover inside rooms:** a free-standing block or a short wall stub in larger rooms.

Maps are deterministic in their seed: layout ``G<seed>``. :func:`validate` checks that every free cell of the
bots' planning grid is connected and reports style metrics (area, loops, dead ends, mean sightline).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

S = 2.4  # m, macro cell
N = 10  # macro cells per side (24 m canvas)
ORIGIN = -12.0
T = 0.3  # m, wall thickness
DOOR_STYLES = ("archway", "wide", "narrow", "offset", "split")

Rect = tuple[float, float, float, float]
RGB = tuple[float, float, float]

CORRIDOR_RGB: RGB = (0.72, 0.71, 0.66)
FILL_RGB: RGB = (0.56, 0.55, 0.52)
ROOM_TINTS: tuple[RGB, ...] = ((0.80, 0.69, 0.50), (0.63, 0.71, 0.60), (0.76, 0.61, 0.53), (0.62, 0.65, 0.73), (0.74, 0.66, 0.74))


@dataclass
class MapSpec:
    """The macro-level description of a generated map (kept for inspection and tests)."""

    seed: int
    mask: np.ndarray          # bool[N, N] (row = j = y, col = i = x): cells inside the play area
    room_of: np.ndarray       # int[N, N]: room id or -1
    open_edges: set           # frozenset({(i, j), (i2, j2)}) of adjacent cells joined
    doors: dict               # edge -> door style (room/corridor edges only)
    shape: str


def _cells_adjacent(i: int, j: int) -> list[tuple[int, int]]:
    return [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]


def _connected(mask: np.ndarray) -> bool:
    cells = list(zip(*np.nonzero(mask.T)))  # (i, j)
    if not cells:
        return False
    seen, stack = {cells[0]}, [cells[0]]
    while stack:
        i, j = stack.pop()
        for a, b in _cells_adjacent(i, j):
            if 0 <= a < N and 0 <= b < N and mask[b, a] and (a, b) not in seen:
                seen.add((a, b))
                stack.append((a, b))
    return len(seen) == len(cells)


def _outline(rng: np.random.Generator) -> tuple[np.ndarray, str]:
    for _ in range(200):
        mask = np.ones((N, N), bool)
        shape = str(rng.choice(["L", "T", "plus", "notched", "U"]))
        if shape == "L":
            a, b = rng.integers(3, 6, size=2)
            cj, ci = rng.integers(2), rng.integers(2)
            mask[(N - b if cj else 0):(N if cj else b), (N - a if ci else 0):(N if ci else a)] = False
        elif shape == "T":
            a, b = rng.integers(2, 4), rng.integers(3, 5)
            mask[:b, :a] = False
            mask[:b, N - a:] = False
        elif shape == "plus":
            k = int(rng.integers(2, 4))
            for sj in (slice(0, k), slice(N - k, N)):
                for si in (slice(0, k), slice(N - k, N)):
                    mask[sj, si] = False
        elif shape == "U":
            a, b = rng.integers(2, 4), rng.integers(3, 6)
            mask[N - b:, (N - a) // 2:(N + a) // 2] = False
        else:  # notched: 2-3 random edge rectangles
            for _ in range(int(rng.integers(2, 4))):
                w, h = rng.integers(2, 4, size=2)
                side = int(rng.integers(4))
                if side == 0:
                    i0, j0 = int(rng.integers(0, N - w + 1)), 0
                elif side == 1:
                    i0, j0 = int(rng.integers(0, N - w + 1)), N - h
                elif side == 2:
                    i0, j0 = 0, int(rng.integers(0, N - h + 1))
                else:
                    i0, j0 = N - w, int(rng.integers(0, N - h + 1))
                mask[j0:j0 + h, i0:i0 + w] = False
        if mask.sum() >= 55 and _connected(mask):
            return mask, shape
    raise RuntimeError("outline generation failed")


def _rooms(rng: np.random.Generator, mask: np.ndarray, extra: int = 0) -> np.ndarray:
    room_of = np.full((N, N), -1, int)
    want = int(rng.integers(2, 5)) + extra
    for _ in range(300):
        if room_of.max() + 1 >= want:
            break
        w, h = (int(v) for v in rng.integers(2, 4, size=2))
        i0, j0 = int(rng.integers(0, N - w + 1)), int(rng.integers(0, N - h + 1))
        block = mask[j0:j0 + h, i0:i0 + w]
        halo = room_of[max(0, j0 - 1):j0 + h + 1, max(0, i0 - 1):i0 + w + 1]
        if block.all() and (halo < 0).all():
            room_of[j0:j0 + h, i0:i0 + w] = room_of.max() + 1
    return room_of


def _edge(a: tuple[int, int], b: tuple[int, int]) -> frozenset:
    return frozenset((a, b))


def generate(seed: int, openness: float = 0.0) -> MapSpec:
    """Macro layout of map ``G<seed>`` (``openness`` 0) or ``G<seed>o<10 x openness>``.

    ``openness`` in [0, 1] (redesign, docs/CAMGAME_AUDIT.md 11) opens the map for longer sightlines while keeping every
    other rule: up to two more rooms, more extra wall openings (+0.4 x openness on the loop probability), and open
    plazas (2 x 2 open corridor blocks) allowed with probability ``openness``. At 0 the random stream and the maps are
    exactly those of the original generator."""
    rng = np.random.default_rng([seed, 2026])
    mask, shape = _outline(rng)
    room_of = _rooms(rng, mask, extra=int(round(2 * openness)))
    cells = [(i, j) for j in range(N) for i in range(N) if mask[j, i]]
    node = {c: (("r", int(room_of[c[1], c[0]])) if room_of[c[1], c[0]] >= 0 else ("c",) + c) for c in cells}
    edges = []
    for (i, j) in cells:
        for (a, b) in ((i + 1, j), (i, j + 1)):
            if a < N and b < N and mask[b, a] and node[(i, j)] != node[(a, b)]:
                edges.append(((i, j), (a, b)))
    parent = {n: n for n in set(node.values())}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    open_edges: set = set()
    for k in rng.permutation(len(edges)):
        a, b = edges[k]
        ra, rb = find(node[a]), find(node[b])
        if ra != rb:
            parent[ra] = rb
            open_edges.add(_edge(a, b))
    # internal room edges are open
    for (i, j) in cells:
        for (a, b) in ((i + 1, j), (i, j + 1)):
            if a < N and b < N and mask[b, a] and room_of[j, i] >= 0 and room_of[j, i] == room_of[b, a]:
                open_edges.add(_edge((i, j), (a, b)))

    def degree(c):
        return sum(1 for d in _cells_adjacent(*c) if _edge(c, d) in open_edges)

    def makes_plaza(a, b) -> bool:
        if openness > 0 and rng.random() < openness:
            return False
        # opening a-b must not complete a 2 x 2 block of corridor cells with all four inner edges open
        for (i, j) in (a, b):
            for di, dj in ((0, 0), (-1, 0), (0, -1), (-1, -1)):
                q = [(i + di, j + dj), (i + di + 1, j + dj), (i + di, j + dj + 1), (i + di + 1, j + dj + 1)]
                if not all(0 <= x < N and 0 <= y < N and mask[y, x] and room_of[y, x] < 0 for x, y in q):
                    continue
                inner = [_edge(q[0], q[1]), _edge(q[2], q[3]), _edge(q[0], q[2]), _edge(q[1], q[3])]
                if all(e in open_edges or e == _edge(a, b) for e in inner):
                    return True
        return False

    # braid: open most dead ends into a neighbour
    p_braid = float(rng.uniform(0.6, 0.85))
    for c in [c for c in cells if room_of[c[1], c[0]] < 0]:
        if degree(c) == 1 and rng.random() < p_braid:
            cand = [d for d in _cells_adjacent(*c) if 0 <= d[0] < N and 0 <= d[1] < N and mask[d[1], d[0]]
                    and _edge(c, d) not in open_edges and not makes_plaza(c, d)]
            if cand:
                open_edges.add(_edge(c, cand[int(rng.integers(len(cand)))]))
    # extra loops
    p_loop = float(rng.uniform(0.08, 0.18)) + 0.4 * openness
    for a, b in edges:
        if _edge(a, b) not in open_edges and rng.random() < p_loop and not makes_plaza(a, b):
            open_edges.add(_edge(a, b))
    # every room gets >= 2 doors
    for r in range(int(room_of.max()) + 1):
        border = [e for e in edges if (room_of[e[0][1], e[0][0]] == r) != (room_of[e[1][1], e[1][0]] == r)]
        doors_now = [e for e in border if _edge(*e) in open_edges]
        rng.shuffle(border)
        for e in border:
            if len(doors_now) >= 2:
                break
            if _edge(*e) not in open_edges:
                open_edges.add(_edge(*e))
                doors_now.append(e)
    doors = {}
    for a, b in edges:
        e = _edge(a, b)
        if e in open_edges and (room_of[a[1], a[0]] >= 0) != (room_of[b[1], b[0]] >= 0):
            doors[e] = str(rng.choice(DOOR_STYLES))
    return MapSpec(seed, mask, room_of, open_edges, doors, shape)


def _x(i: float) -> float:
    return ORIGIN + S * i


def _segment_with_door(fixed: float, lo: float, hi: float, vertical: bool, style: str | None,
                       flip: bool) -> list[Rect]:
    """Wall pieces along one cell edge (from lo to hi at coordinate ``fixed``), leaving the door's gaps."""
    gaps: list[tuple[float, float]] = []
    L = hi - lo
    if style == "archway":
        return []
    if style == "wide":
        gaps = [(lo + (L - 1.6) / 2, lo + (L + 1.6) / 2)]
    elif style == "narrow":
        gaps = [(lo + (L - 1.4) / 2, lo + (L + 1.4) / 2)]
    elif style == "offset":
        gaps = [(lo + 0.15, lo + 1.55)] if not flip else [(hi - 1.55, hi - 0.15)]
    elif style == "split":
        big, slit = (lo, lo + 1.4), (lo + 1.4 + 0.3, lo + 1.4 + 0.3 + 0.7)
        gaps = [big, slit] if not flip else [(hi - (slit[1] - lo), hi - (slit[0] - lo)), (hi - 1.4, hi)]
    pieces, cur = [], lo - T / 2
    for g0, g1 in gaps:
        if g0 - cur > 1e-6:
            pieces.append((cur, g0))
        cur = g1
    if hi + T / 2 - cur > 1e-6:
        pieces.append((cur, hi + T / 2))
    out = []
    for a, b in pieces:
        out.append((fixed - T / 2, a, fixed + T / 2, b) if vertical else (a, fixed - T / 2, b, fixed + T / 2))
    return out


def _merge(rects: list[tuple[Rect, RGB]]) -> list[tuple[Rect, RGB]]:
    """Merge collinear touching wall pieces of the same colour (fewer rectangles to ray-cast)."""
    changed = True
    rects = list(rects)
    while changed:
        changed = False
        for k in range(len(rects)):
            for m in range(k + 1, len(rects)):
                (a, ca), (b, cb) = rects[k], rects[m]
                if ca != cb:
                    continue
                if abs(a[0] - b[0]) < 1e-9 and abs(a[2] - b[2]) < 1e-9 and (abs(a[3] - b[1]) < 1e-9 or abs(b[3] - a[1]) < 1e-9 or (a[1] <= b[3] and b[1] <= a[3])):
                    rects[k] = ((a[0], min(a[1], b[1]), a[2], max(a[3], b[3])), ca)
                elif abs(a[1] - b[1]) < 1e-9 and abs(a[3] - b[3]) < 1e-9 and (abs(a[2] - b[0]) < 1e-9 or abs(b[2] - a[0]) < 1e-9 or (a[0] <= b[2] and b[0] <= a[2])):
                    rects[k] = ((min(a[0], b[0]), a[1], max(a[2], b[2]), a[3]), ca)
                else:
                    continue
                rects.pop(m)
                changed = True
                break
            if changed:
                break
    return rects


def walls(spec: MapSpec) -> list[tuple[Rect, RGB]]:
    """Wall rectangles and colours of a generated map (the canvas perimeter is added by layouts.Layout)."""
    mask, room_of = spec.mask, spec.room_of
    rng = np.random.default_rng([spec.seed, 77])
    out: list[tuple[Rect, RGB]] = []

    def color_of(a, b) -> RGB:
        for (i, j) in (a, b):
            if 0 <= i < N and 0 <= j < N and room_of[j, i] >= 0:
                return ROOM_TINTS[int(room_of[j, i]) % len(ROOM_TINTS)]
        return CORRIDOR_RGB

    for j in range(N):
        for i in range(N):
            if not mask[j, i]:
                out.append(((_x(i), _x(j), _x(i + 1), _x(j + 1)), FILL_RGB))
                continue
            for (a, b), vertical in (((i + 1, j), True), ((i, j + 1), False)):
                if not (a < N and b < N) or not mask[b, a]:
                    continue
                e = _edge((i, j), (a, b))
                same_room = room_of[j, i] >= 0 and room_of[j, i] == room_of[b, a]
                if same_room or (e in spec.open_edges and e not in spec.doors):
                    continue
                style = spec.doors.get(e) if e in spec.open_edges else None
                if vertical:
                    pieces = _segment_with_door(_x(i + 1), _x(j), _x(j + 1), True, style, bool(rng.integers(2)))
                else:
                    pieces = _segment_with_door(_x(j + 1), _x(i), _x(i + 1), False, style, bool(rng.integers(2)))
                out += [(p, color_of((i, j), (a, b))) for p in pieces]
    # cover inside larger rooms
    for r in range(int(room_of.max()) + 1):
        js, is_ = np.nonzero(room_of == r)
        w, h = is_.max() - is_.min() + 1, js.max() - js.min() + 1
        if w * h >= 6 and rng.random() < 0.8:
            cx, cy = (_x(is_.min()) + _x(is_.max() + 1)) / 2, (_x(js.min()) + _x(js.max() + 1)) / 2
            tint = ROOM_TINTS[r % len(ROOM_TINTS)]
            if rng.random() < 0.5:
                k = float(rng.uniform(0.5, 0.65))
                out.append(((cx - k, cy - k, cx + k, cy + k), tint))
            else:
                L = float(rng.uniform(1.0, 1.6))
                out.append(((cx - L, cy - T / 2, cx + L, cy + T / 2), tint) if w >= h else ((cx - T / 2, cy - L, cx + T / 2, cy + L), tint))
    corr = [r for r in out if r[1] != FILL_RGB]
    fill = [r for r in out if r[1] == FILL_RGB]
    return _merge(fill) + _merge(corr)


def style_metrics(layout) -> dict:
    """Area, mean sightline (m) from free points, and the planning-grid loop count of a layout."""
    from hideseek.camgame.camera import ray_walls
    from hideseek.camgame.gridbots import GridMap

    g = GridMap(layout)
    free = np.flatnonzero(g.free)
    rng = np.random.default_rng(0)
    pts = free[rng.integers(free.size, size=min(150, free.size))]
    ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    sl = [ray_walls(float(g.cx[p]), float(g.cy[p]), np.cos(ang), np.sin(ang), layout.walls_array)[0].mean() for p in pts]
    n_edges = sum(len(v) for v in g.nbr) // 2
    return {"free_area_m2": float(free.size * 0.25), "mean_sightline_m": float(np.mean(sl)),
            "planning_cells": int(free.size), "cycle_rank": int(n_edges - free.size + 1)}
