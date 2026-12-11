"""2x2 analysis (docs/CAMGAME_AUDIT.md 10.6, 10.9): world model (ours: opponent-supervised; vanilla: probe belief) x
actor input (belief, uniform grid), per role, on the test evaluations of every training seed.

Inputs: evaluation JSONs (``scripts/camgame/evaluate.py``, schema 2) in one directory per family, e.g.
``--ours runs/camgame/eval/matched_G_c60 --vanilla runs/camgame/eval/matched_V_c60`` for the Seeker at 60 cycles. The
family of every file is checked against its recorded provenance (``probe_belief`` in the configs = vanilla).

Per cell (family, arm): mean tags per round (Seeker: tags made; Hider: tags conceded) with a 95% hierarchical
bootstrap interval (training seeds, then rounds), plus exposure (share of steps the Seeker sees the Hider), Seeker
coverage and sightings. Contrasts, each paired by training seed and evaluation-round seed (identical starts):

* reading the belief, within each family: belief - uniform (same shared world model: the tightest comparison);
* opponent supervision, per arm: ours - vanilla (different world models with the same data and budget; the training
  seed pairs the actor initialisation and the evaluation rounds, not the world model);
* full method vs vanilla Dreamer: ours-belief - vanilla-uniform;
* interaction: (ours belief - ours uniform) - (vanilla belief - vanilla uniform).

Verdicts as in ``hideseek/camgame/arm_analysis.py``: the interval excludes 0 in the role's favourable direction
(Seeker up, Hider down) -> beneficial, the other way -> harmful, else inconclusive.

    python scripts/camgame/analyze_2x2.py --role seeker --ours runs/camgame/eval/matched_G_c60 \
        --vanilla runs/camgame/eval/matched_V_c60 --out runs/camgame/eval/analysis_2x2_seeker_c60.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame.arm_analysis import verdict  # noqa: E402

METRICS = {"tags": "tags", "exposure": "seeker_in_view_frac", "seeker_cells": "seeker_cells_2m",
           "hider_cells": "hider_cells_2m", "seeker_sightings": "seeker_sightings"}


EXPECT_ROUNDS = 0  # set by --expect-rounds (final analysis: 200)
CONDITION: dict = {}  # per (map split, action mode): every paired file shares these (review RD-05A/B)
GAME_RULES: dict = {}  # across all groups: the full gameplay configuration and the checkpoint budget


def _check_condition(p: pathlib.Path, ev: dict, side: dict, role: str, group: str) -> None:
    game = {k: v for k, v in ev["game"].items() if k not in ("layouts", "layout", "render")}
    ck = pathlib.Path(side["path"]).name  # c<cycle>.pt (iteration 1 also final.pt)
    rules = {"game": game, "checkpoint": ck}
    if not GAME_RULES:
        GAME_RULES.update(rules)
    elif rules != GAME_RULES:
        raise SystemExit(f"{p}: game rules or checkpoint {rules} differ from {GAME_RULES}")
    key = {"map_pool": ev.get("map_pool"), "opponent": ev["hider" if role == "seeker" else "seeker"],
           "round_seeds": sorted(r["seed"] for r in ev["per_round"]),
           "layouts": {str(r["seed"]): r.get("layout") for r in ev["per_round"]}}  # same map per round seed (RD-05B)
    if EXPECT_ROUNDS and len(key["round_seeds"]) != EXPECT_ROUNDS:
        raise SystemExit(f"{p}: {len(key['round_seeds'])} rounds, expected {EXPECT_ROUNDS}")
    if group not in CONDITION:
        CONDITION[group] = key
    elif key != CONDITION[group]:
        raise SystemExit(f"{p}: map pool, opponent or round seeds differ within {group}; refusing to pair")
    seeds = [r["seed"] for r in ev["per_round"]]
    if len(seeds) != len(set(seeds)):
        raise SystemExit(f"{p}: duplicate round seeds")


def load(d: pathlib.Path, family: str, role: str, maps: str, mode: str) -> dict:
    """{(arm, training seed): {round seed: {metric: value}}} for one family, role, map split and action mode."""
    out = {}
    for p in sorted(d.glob("*.json")):
        ev = json.loads(p.read_text())
        if "per_round" not in ev or ev.get("maps") != maps:
            continue
        side = (ev.get("learned") or {}).get(role)
        if not side or side.get("run_kind") != "matched":
            continue
        if (ev.get(role) or "").split(":")[0] != mode:
            continue
        _check_condition(p, ev, side, role, f"{maps}/{mode}")
        fam = "vanilla" if "probe_belief" in side["configs"] else "ours"
        if fam != family:
            raise SystemExit(f"{p}: provenance says {fam}, directory given as {family}")
        key = (side["actor_input"], int(side["training_seed"]))
        if key in out:
            raise SystemExit(f"{p}: duplicate evaluation for {family} {key}")
        out[key] = {r["seed"]: {m: (r.get(k) if r.get(k) is not None else np.nan) for m, k in METRICS.items()} for r in ev["per_round"]}
    return out


def boot(groups: list[np.ndarray], n: int, rng: np.random.Generator) -> np.ndarray:
    """Hierarchical bootstrap of the mean over groups (training seeds) of per-group means (rounds)."""
    k = len(groups)
    out = np.empty(n)
    for b in range(n):
        idx = rng.integers(k, size=k)
        out[b] = np.mean([np.nanmean(groups[i][rng.integers(len(groups[i]), size=len(groups[i]))]) for i in idx])
    return out


def contrast(a: dict, b: dict, metric: str, n: int, rng) -> dict | None:
    """Paired a - b over shared training seeds and round seeds."""
    seeds = sorted(set(a) & set(b))
    diffs = []
    for s in seeds:
        rs = sorted(set(a[s]) & set(b[s]))
        diffs.append(np.array([a[s][r][metric] - b[s][r][metric] for r in rs], float))
    if not diffs:
        return None
    est = float(np.mean([np.nanmean(x) for x in diffs]))
    bs = boot(diffs, n, rng)
    lo, hi = (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))) if len(seeds) > 1 or len(diffs[0]) > 1 else (est, est)
    return {"seeds": seeds, "rounds_per_seed": [len(x) for x in diffs], "difference": est, "ci95": [lo, hi]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("seeker", "hider"), required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--vanilla", required=True)
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-seeds", nargs="*", type=int, default=None, help="final analysis: refuse unless every cell has these seeds")
    ap.add_argument("--require-cells", nargs="*", default=None, help="e.g. ours/belief vanilla/prior: cells that must exist in every split and mode")
    ap.add_argument("--expect-rounds", type=int, default=0, help="final analysis: every evaluation must hold exactly this many rounds")
    a = ap.parse_args()
    global EXPECT_ROUNDS
    EXPECT_ROUNDS = a.expect_rounds
    rng = np.random.default_rng(0)
    res = {"role": a.role, "ours_dir": a.ours, "vanilla_dir": a.vanilla, "results": {}}
    for maps in ("train", "heldout"):
        for mode in ("agent", "agent_sample"):
            data = {fam: load(ROOT / d, fam, a.role, maps, mode) for fam, d in (("ours", a.ours), ("vanilla", a.vanilla))}
            cells = {(fam, arm): {s: v for (ar, s), v in data[fam].items() if ar == arm}
                     for fam in data for arm in ("belief", "prior")}
            block = {"cells": {}, "contrasts": {}}
            if a.require_seeds is not None:
                need = [tuple(c.split("/")) for c in a.require_cells] if a.require_cells else [k for k, v in cells.items() if v]
                for key in need:
                    if sorted(cells.get(key, {})) != sorted(a.require_seeds):
                        raise SystemExit(f"{maps}/{mode} {key}: seeds {sorted(cells.get(key, {}))}, required {a.require_seeds}")
            for (fam, arm), per_seed in cells.items():
                if not per_seed:
                    continue
                block["cells"][f"{fam}/{arm}"] = {}
                for m in METRICS:
                    groups = [np.array([r[m] for r in v.values()], float) for v in per_seed.values()]
                    bs = boot(groups, a.n_boot, rng)
                    block["cells"][f"{fam}/{arm}"][m] = {"mean": float(np.mean([np.nanmean(g) for g in groups])),
                                                         "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                                                         "seeds": sorted(per_seed)}
            defs = {"belief_vs_uniform/ours": (("ours", "belief"), ("ours", "prior")),
                    "belief_vs_uniform/vanilla": (("vanilla", "belief"), ("vanilla", "prior")),
                    "supervision/belief_actor": (("ours", "belief"), ("vanilla", "belief")),
                    "supervision/uniform_actor": (("ours", "prior"), ("vanilla", "prior")),
                    "full_method_vs_vanilla_dreamer": (("ours", "belief"), ("vanilla", "prior"))}
            for name, (x, y) in defs.items():
                c = contrast(cells[x], cells[y], "tags", a.n_boot, rng)
                if c:
                    c["verdict"] = verdict(a.role, *c["ci95"])
                    block["contrasts"][name] = c
            # interaction: per training seed and round, (ob - op) - (vb - vp)
            ob, op, vb, vp = (cells[k] for k in (("ours", "belief"), ("ours", "prior"), ("vanilla", "belief"), ("vanilla", "prior")))
            seeds = sorted(set(ob) & set(op) & set(vb) & set(vp))
            if seeds:
                diffs = []
                for s in seeds:
                    rs = sorted(set(ob[s]) & set(op[s]) & set(vb[s]) & set(vp[s]))
                    diffs.append(np.array([(ob[s][r]["tags"] - op[s][r]["tags"]) - (vb[s][r]["tags"] - vp[s][r]["tags"]) for r in rs]))
                bs = boot(diffs, a.n_boot, rng)
                block["contrasts"]["interaction"] = {"seeds": seeds, "difference": float(np.mean([x.mean() for x in diffs])),
                                                     "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}
            res["results"][f"{maps}/{mode}"] = block
    pathlib.Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))
    for k, b in res["results"].items():
        for c, v in b["cells"].items():
            print(f"  {k} {c}: tags {v['tags']['mean']:.2f} [{v['tags']['ci95'][0]:.2f}, {v['tags']['ci95'][1]:.2f}] seeds {v['tags']['seeds']}")
        for c, v in b["contrasts"].items():
            print(f"  {k} {c}: {v['difference']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] {v.get('verdict', '')}")


if __name__ == "__main__":
    main()
