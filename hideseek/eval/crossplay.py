"""Stage 2 cross-play matrix (AGENTS.md §8, §9): Hider generation i x Seeker generation j.

It finds ``gen{k}_seeker.pt`` / ``gen{k}_hider.pt`` in a directory. Every Hider generation
(plus the scripted bots) plays every Seeker generation (plus the scripted bots) on the fixed
evaluation list. Each cell stores the full ``aggregate`` metrics, and the JSON also carries
capture-rate and survival matrices for plotting.

Example:
  pixi run python -m hideseek.eval.crossplay --gen-dir runs/s2/ours/s0 --dreamer-configs hideseek ours \
      --episodes-per-cell 200 --out runs/s2/ours/s0/eval/crossplay.json
"""

from __future__ import annotations

import argparse
import math
import pathlib
import re
from typing import Optional, Sequence

from hideseek.env import constants as C
from hideseek.eval.evaluate import eval_episodes, make_policy, run_matchup, write_json
from hideseek.eval.metrics import aggregate
from hideseek.runmeta import find_run_meta

GEN_RE = re.compile(r"^gen(\d+)_(seeker|hider)\.pt$")


def find_generations(gen_dir: pathlib.Path) -> dict[str, dict[int, pathlib.Path]]:
    """{"seeker": {k: path}, "hider": {k: path}} for every gen{k}_{role}.pt in ``gen_dir``."""
    out: dict[str, dict[int, pathlib.Path]] = {"seeker": {}, "hider": {}}
    for p in sorted(pathlib.Path(gen_dir).glob("gen*_*.pt")):
        m = GEN_RE.match(p.name)
        if m:
            out[m.group(2)][int(m.group(1))] = p
    return out


def crossplay(
    gen_dir: pathlib.Path,
    dreamer_configs: Sequence[str],
    episodes_per_cell: int = 200,
    scripted: Sequence[str] = ("scripted_medium",),
    n_envs: int = 32,
    device: str = "cuda:0",
    sample: bool = False,
    dreamer_overrides: Optional[dict] = None,
    only: Optional[str] = None,
) -> dict:
    """Play the full matrix. Rows = Hider entries, columns = Seeker entries.

    ``only="gen{k}_{role}"`` plays just that generation against every entry of the other role
    (one row or one column): the incremental cross-play after a Stage 2 phase.
    """
    gens = find_generations(gen_dir)
    hiders = [(f"gen{k}", f"dreamer:{p}") for k, p in sorted(gens["hider"].items())] + [(s, s) for s in scripted]
    seekers = [(f"gen{k}", f"dreamer:{p}") for k, p in sorted(gens["seeker"].items())] + [(s, s) for s in scripted]
    if only:
        m = GEN_RE.match(f"{only}.pt")
        if not m or int(m.group(1)) not in gens[m.group(2)]:
            raise ValueError(f"--only {only}: no {only}.pt in {gen_dir}")
        if m.group(2) == "hider":
            hiders = [h for h in hiders if h[0] == f"gen{m.group(1)}"]
        else:
            seekers = [s for s in seekers if s[0] == f"gen{m.group(1)}"]
    n_per_preset = max(1, math.ceil(episodes_per_cell / len(C.PRESET_NAMES)))
    eps = eval_episodes(n_per_preset)  # ceil(episodes_per_cell / 4) per preset
    cells: dict = {}
    capture = []
    survival = []
    for h_name, h_spec in hiders:
        row_c, row_s = [], []
        for s_name, s_spec in seekers:
            if h_spec == s_spec and not h_spec.startswith("dreamer:"):
                row_c.append(None)  # scripted vs the same scripted entry is not informative
                row_s.append(None)
                continue
            seeker = make_policy(s_spec, C.SEEKER, sample, dreamer_configs, device, dreamer_overrides)
            hider = make_policy(h_spec, C.HIDER, sample, dreamer_configs, device, dreamer_overrides)
            agg = aggregate(run_matchup(seeker, hider, eps, n_envs=n_envs))
            cells[f"{h_name}|{s_name}"] = agg
            row_c.append(agg["capture_rate"])
            row_s.append(agg["hider_survival_ratio"])
        capture.append(row_c)
        survival.append(row_s)
    return {
        "gen_dir": str(gen_dir),
        "only": only,
        "hiders": [n for n, _ in hiders],
        "seekers": [n for n, _ in seekers],
        "episodes_per_cell": len(eps),
        "action_mode": "sample" if sample else "mode",
        "capture_rate": capture,
        "hider_survival_ratio": survival,
        "cells": cells,
        # Traceability: the run_meta of every generation in the matrix (sidecar copies in the gens dir).
        "run_meta": {f"gen{k}_{role}": find_run_meta(p) for role in ("hider", "seeker") for k, p in sorted(gens[role].items())
                     if (role == "hider" and any(h[0] == f"gen{k}" for h in hiders))
                     or (role == "seeker" and any(x[0] == f"gen{k}" for x in seekers))},
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-dir", type=pathlib.Path, required=True)
    ap.add_argument("--dreamer-configs", nargs="*", default=["hideseek", "ours"])
    ap.add_argument("--episodes-per-cell", type=int, default=200)
    ap.add_argument("--scripted", nargs="*", default=["scripted_medium"])
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--only", default=None, help="gen{k}_{role}: only that generation vs the other role")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    res = crossplay(args.gen_dir, args.dreamer_configs, args.episodes_per_cell, args.scripted, args.envs, args.device,
                    args.sample, only=args.only)
    write_json(res, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
