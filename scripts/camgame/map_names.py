"""Reader-facing map names (Kevin, 2026-12-09: "option 2", by sightline). Internal ids (``G<seed>o10``) stay in code,
data and checkpoints; papers, figures, the project page and the browser game show these names.

Rule: the 48 training maps are sorted by mean sightline (``configs/camgame_maps.json`` metrics; ties by id) and split
into three groups of 16, numbered by sightline within each group: Close-quarters 1-16 (shortest), Mixed 1-16, Open
1-16. The 12 held-out maps are classified with the training cut-offs (midpoints between the 16th/17th and 32nd/33rd
training values) and named "New close-quarters k", "New mixed k", "New open k", again by sightline.

    python scripts/camgame/map_names.py      # writes configs/camgame_map_names.json
"""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
GROUPS = ("Close-quarters", "Mixed", "Open")


def build() -> dict:
    d = json.loads((ROOT / "configs/camgame_maps.json").read_text())
    m = d["metrics"]
    key = lambda n: (m[n]["mean_sightline_m"], n)
    tr = sorted(d["train"], key=key)
    assert len(tr) == 48
    s = [m[n]["mean_sightline_m"] for n in tr]
    cuts = ((s[15] + s[16]) / 2, (s[31] + s[32]) / 2)
    names = {}
    for g, k in zip(GROUPS, range(3)):
        for i, n in enumerate(tr[16 * k:16 * (k + 1)]):
            names[n] = f"{g} {i + 1}"
    count: dict = {}
    for n in sorted(d["heldout"], key=key):
        v = m[n]["mean_sightline_m"]
        g = GROUPS[0] if v < cuts[0] else (GROUPS[1] if v < cuts[1] else GROUPS[2])
        count[g] = count.get(g, 0) + 1
        names[n] = f"New {g.lower()} {count[g]}"
    ranges = {g: [min(m[n]["mean_sightline_m"] for n in tr[16 * k:16 * (k + 1)]),
                  max(m[n]["mean_sightline_m"] for n in tr[16 * k:16 * (k + 1)])] for k, g in enumerate(GROUPS)}
    return {"rule": __doc__.split("\n\n")[1].replace("\n", " "), "cutoffs_m": [round(c, 3) for c in cuts],
            "train_sightline_ranges_m": ranges, "names": names}


def main() -> None:
    out = ROOT / "configs/camgame_map_names.json"
    out.write_text(json.dumps(build(), indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
