"""Validated data inventories (docs/REDESIGN_PLAN.md, review RD-02): training reads only files that
``scripts/camgame/validate_chases.py`` validated, with matching SHA-256 digests."""

from __future__ import annotations

import hashlib
import json
import pathlib


def checked_files(data_dir: pathlib.Path, split: str, limit: int | None = None, verify_digests: bool = True) -> list[pathlib.Path]:
    """The split's files in seed order (the first ``limit``). If ``data_dir/validation.json`` exists it must say
    valid, list exactly these files, and (``verify_digests``) match their digests; directories without a validation
    (iteration-1 data) are read as before."""
    files = sorted((data_dir / split).glob("round_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    vp = data_dir / "validation.json"
    if not vp.exists():
        return files[:limit]
    v = json.loads(vp.read_text())
    if not v.get("valid"):
        raise SystemExit(f"{vp}: the data did not pass validation")
    inv = v["inventory"][split]
    if sorted(inv) != sorted(p.name for p in files):
        raise SystemExit(f"{data_dir / split}: files differ from the validated inventory")
    files = files[:limit]
    if verify_digests:
        for p in files:
            if hashlib.sha256(p.read_bytes()).hexdigest() != inv[p.name]:
                raise SystemExit(f"{p}: digest differs from the validated inventory")
    return files
