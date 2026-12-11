"""Map pools (docs/CAMGAME.md, "Maps"): which layouts are trained on, held out and offered on the website.

The lists live in ``configs/camgame_maps.json``, written by ``scripts/camgame/make_maps.py`` after validating each
generated map (every free cell of the planning grid reachable, spawns possible). ``H`` (the hand-built hallway
map) is always in the training pool.
"""

from __future__ import annotations

import json
import pathlib
from functools import lru_cache

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAPS_FILE = ROOT / "configs" / "camgame_maps.json"


@lru_cache(maxsize=None)
def pools() -> dict:
    return json.loads(MAPS_FILE.read_text())


def pool(name: str) -> tuple[str, ...]:
    """``train``, ``heldout`` or ``web``."""
    return tuple(pools()[name])


def display_name(layout: str) -> str:
    """Reader-facing name of a map (``configs/camgame_map_names.json``, e.g. ``Open 6``); the id itself if unnamed."""
    import json
    import pathlib

    p = pathlib.Path(__file__).resolve().parents[2] / "configs" / "camgame_map_names.json"
    return json.loads(p.read_text())["names"].get(str(layout), str(layout))
