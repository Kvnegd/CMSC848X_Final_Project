"""Self-play progress per role (docs/CAMGAME_AUDIT.md 10.5) from runs/camgame/eval/selfplay/<run>/c<cycle>_*.json.

For each evaluated snapshot (cycle), greedy, 40 development rounds: Seeker tags vs the scripted medium Hider and vs the
frozen initial Hider (gen1); Hider tags conceded vs the scripted medium Seeker and vs the frozen initial Seeker; plus
exposure (share of steps the Seeker sees the Hider) and Seeker coverage. Progress rule: at two consecutive evaluations,
Seeker tags >= gen1 + 0.15 (Hider: conceded <= gen1 - 0.3) against the scripted opponent, and better than gen1
against the frozen initial opponent. Paired bootstrap over the 40 shared seeds for the difference to cycle 0.

    python scripts/camgame/summarize_selfplay.py runs/camgame/eval/selfplay/<run>
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

import numpy as np


def load(p: pathlib.Path) -> dict:
    d = json.loads(p.read_text())
    r = d["per_round"]
    return {"seeds": [x["seed"] for x in r], "tags": np.array([x["tags"] for x in r], float),
            "seen": np.array([x["seeker_in_view_frac"] for x in r], float),
            "cells": np.array([x["seeker_cells_2m"] for x in r], float)}


def paired_ci(a: np.ndarray, b: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    d = a - b
    bs = rng.choice(d, size=(n, len(d))).mean(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main() -> None:
    E = pathlib.Path(sys.argv[1])
    cyc = sorted({int(m.group(1)) for p in E.glob("c*_*.json") if (m := re.match(r"c(\d+)_", p.name))})
    out = {"run": E.name, "rows": []}
    base = {}
    for c in cyc:
        row = {"cycle": c}
        for k in ("seeker_vs_scripted", "seeker_vs_gen1", "hider_vs_scripted", "hider_vs_gen1"):
            p = E / f"c{c}_{k}.json"
            if not p.exists():
                continue
            v = load(p)
            if c == cyc[0]:
                base[k] = v
            row[k] = {"tags": float(v["tags"].mean()), "seeker_sees_hider": float(v["seen"].mean()),
                      "seeker_cells": float(v["cells"].mean())}
            if k in base and base[k]["seeds"] == v["seeds"] and c != cyc[0]:
                row[k]["diff_to_start"] = paired_ci(v["tags"], base[k]["tags"])
        out["rows"].append(row)
    def improved(rows, k, sign, thr):
        ok = [r for r in rows if k in r and "diff_to_start" in r[k] and sign * r[k]["diff_to_start"][0] >= thr]
        return [r["cycle"] for r in ok]
    rows = out["rows"]
    s_ok = set(improved(rows, "seeker_vs_scripted", 1, 0.15)) & set(improved(rows, "seeker_vs_gen1", 1, 1e-9))
    h_ok = set(improved(rows, "hider_vs_scripted", -1, 0.3)) & set(improved(rows, "hider_vs_gen1", -1, 1e-9))
    def consecutive(ok):
        cs = [r["cycle"] for r in rows]
        return any(cs[i] in ok and cs[i + 1] in ok for i in range(len(cs) - 1))
    out["progress"] = {"seeker_cycles_meeting_rule": sorted(s_ok), "hider_cycles_meeting_rule": sorted(h_ok),
                       "seeker_improving": consecutive(s_ok), "hider_improving": consecutive(h_ok)}
    (E / "progress.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(r["cycle"], {k: (round(v["tags"], 2), [round(x, 2) for x in v.get("diff_to_start", [])]) for k, v in r.items() if k != "cycle"})
    print(out["progress"])


if __name__ == "__main__":
    main()
