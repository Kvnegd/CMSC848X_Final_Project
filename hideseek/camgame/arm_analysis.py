"""Paired analysis of the matched-arm comparison (belief vs prior actor), from evaluation JSONs.

Plan: docs/CAMGAME.md "Analysis plan" (pre-registered 2026-12-06, amended 2026-12-07), made explicit here.

* **Conditions come from metadata, not file names.** Every evaluation JSON (``scripts/camgame/evaluate.py``,
  schema 2) records the resolved provenance of each learned side. The side under test is the one trained by
  ``train_arms.py`` (``run_kind == "arm"``); its role, arm (``actor_input``), training seed and frozen world
  model come from there. A condition is (role, opponent identity, map split and pool, game settings).
* **Pairing.** Within a condition, the belief and prior evaluations of the same training seed are joined, and
  their rounds are joined by evaluation-round seed (identical starts). Duplicates, missing partners, different
  world models within a pair and unmatched round seeds are reported in ``coverage``; a duplicate or a
  world-model mismatch is an error, a missing partner leaves the seed out and is listed.
* **Statistic.** Per paired round, belief minus prior distinct tags (Seeker: tags made; Hider: tags conceded).
  Per training seed, the mean paired difference; the estimate is the mean over seeds. 95% interval by
  hierarchical bootstrap: resample training seeds, then paired rounds within each seed (both arms of a pair
  always move together).
* **Verdict per role.** Seeker: ``beneficial`` if the interval is above 0, ``harmful`` if below; Hider:
  ``beneficial`` if below 0 (fewer tags conceded), ``harmful`` if above; otherwise ``inconclusive``. A zero-width
  interval at 0 is ``inconclusive``.
* **What the interval conditions on** is stated per result: the actor seeds share the frozen world model(s)
  listed, the fixed opponent and the map pool, so it does not include world-model training variability.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any, Iterable

import numpy as np

GAME_KEYS = ("round_steps", "freeze_steps", "seeker_turn_while_frozen", "hider_burst_steps", "hider_burst_speed",
             "seeker_speed", "hider_speed", "image_size")


class AnalysisError(ValueError):
    """Evaluation files that cannot be paired safely (duplicates, mismatched conditions, missing provenance)."""


def _short(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:12]


def row_from_eval(ev: dict[str, Any], name: str = "?") -> dict[str, Any]:
    """The arm side, its condition and per-round tags from one evaluation JSON."""
    learned = ev.get("learned")
    if ev.get("schema") != 2 or learned is None:
        raise AnalysisError(f"{name}: no recorded provenance (schema {ev.get('schema')}); re-evaluate with evaluate.py")
    arms = {r: v for r, v in learned.items() if v.get("run_kind") in ("arm", "matched")}
    if len(arms) != 1:
        raise AnalysisError(f"{name}: expected exactly one side trained by train_arms.py / train_matched.py, found {sorted(arms)}")
    role, side = next(iter(arms.items()))
    if side["role"] != role:
        raise AnalysisError(f"{name}: side {role} holds a {side['role']} checkpoint")
    opp_role = "hider" if role == "seeker" else "seeker"
    opp = learned.get(opp_role)
    opp_id = {"kind": "checkpoint", "sha256": opp["sha256"], "path": opp["path"], "actor_input": opp["actor_input"]} \
        if opp else {"kind": "scripted", "spec": ev[opp_role]}
    game = {k: ev["game"].get(k) for k in GAME_KEYS}
    maps = {"split": ev.get("maps"), "pool": sorted(ev.get("map_pool") or [])}
    tags: dict[int, float] = {}
    for r in ev["per_round"]:
        if int(r["seed"]) in tags:
            raise AnalysisError(f"{name}: evaluation-round seed {r['seed']} appears twice")
        tags[int(r["seed"])] = float(r["tags"])
    if side.get("training_seed") is None:
        raise AnalysisError(f"{name}: the arm checkpoint has no recorded training seed")
    return {"file": name, "role": role, "arm": side["actor_input"], "train_seed": int(side["training_seed"]),
            "wm": (side.get("world_model") or {}).get("sha256") or (side.get("world_model") or {}).get("path"),
            "checkpoint": side["sha256"], "opponent": opp_id, "maps": maps, "game": game, "tags": tags,
            "sampled": bool(side.get("sampled_actions"))}


def condition_key(row: dict[str, Any]) -> str:
    opp = row["opponent"]
    o = opp["spec"] if opp["kind"] == "scripted" else f"ckpt:{opp['sha256'][:12]}"
    return f"{row['role']}|{o}|{row['maps']['split']}:{_short(row['maps']['pool'])}|game:{_short(row['game'])}|" \
           f"{'sampled' if row['sampled'] else 'greedy'}"


def hier_boot_paired(diffs: list[np.ndarray], n: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap distribution of the mean over training seeds of the mean paired difference per seed."""
    k = len(diffs)
    out = np.empty(n)
    for i in range(n):
        out[i] = np.mean([d[rng.integers(d.size, size=d.size)].mean() for d in (diffs[j] for j in rng.integers(k, size=k))])
    return out


def verdict(role: str, lo: float, hi: float) -> str:
    good_up = role == "seeker"
    if lo > 0:
        return "beneficial" if good_up else "harmful"
    if hi < 0:
        return "harmful" if good_up else "beneficial"
    return "inconclusive"


def analyse(rows: Iterable[dict[str, Any]], n_boot: int = 4000, seed: int = 0) -> dict[str, Any]:
    """Coverage and paired results per condition (see module docstring)."""
    rows = list(rows)
    cond: dict[str, dict[tuple[str, int], dict]] = defaultdict(dict)
    meta: dict[str, dict] = {}
    for r in rows:
        key = condition_key(r)
        slot = (r["arm"], r["train_seed"])
        if slot in cond[key]:
            raise AnalysisError(f"duplicate {r['arm']} seed {r['train_seed']} in {key}: {cond[key][slot]['file']} and {r['file']}")
        cond[key][slot] = r
        meta[key] = {"role": r["role"], "opponent": r["opponent"], "maps": r["maps"], "game": r["game"],
                     "actions": "sampled" if r["sampled"] else "greedy"}
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"coverage": {}, "results": {}}
    for key in sorted(cond):
        cells = cond[key]
        seeds = sorted({s for _, s in cells})
        cov = {"seeds": {str(s): sorted(a for a, t in cells if t == s) for s in seeds}, "missing_partner": [],
               "unmatched_round_seeds": {}, "world_models": sorted({str(c["wm"]) for c in cells.values()})}
        diffs, per_seed = [], {}
        for s in seeds:
            if ("belief", s) not in cells or ("prior", s) not in cells:
                cov["missing_partner"].append(s)
                continue
            b, q = cells[("belief", s)], cells[("prior", s)]
            if b["wm"] != q["wm"]:
                raise AnalysisError(f"{key} seed {s}: belief and prior arms have different world models ({b['wm']} vs {q['wm']})")
            common = sorted(set(b["tags"]) & set(q["tags"]))
            only = sorted(set(b["tags"]) ^ set(q["tags"]))
            if only:
                cov["unmatched_round_seeds"][str(s)] = len(only)
            if not common:
                cov["missing_partner"].append(s)
                continue
            d = np.array([b["tags"][e] - q["tags"][e] for e in common])
            diffs.append(d)
            per_seed[str(s)] = {"difference": float(d.mean()), "belief": float(np.mean([b["tags"][e] for e in common])),
                                "prior": float(np.mean([q["tags"][e] for e in common])), "paired_rounds": int(d.size)}
        out["coverage"][key] = cov
        if not diffs:
            out["results"][key] = {**meta[key], "status": "no complete pair", "paired_seeds": 0}
            continue
        est = float(np.mean([d.mean() for d in diffs]))
        boots = hier_boot_paired(diffs, n_boot, rng)
        lo, hi = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
        wms = cov["world_models"]
        role = meta[key]["role"]
        out["results"][key] = {
            **meta[key], "status": "complete" if not cov["missing_partner"] else "partial",
            "paired_seeds": len(diffs), "paired_rounds_per_seed": [int(d.size) for d in diffs],
            "difference": est, "ci95": [lo, hi], "per_seed": per_seed,
            "outcome": "tags made (higher is better)" if role == "seeker" else "tags conceded (lower is better)",
            "verdict": verdict(role, lo, hi),
            "conditions_on": (f"{len(diffs)} actor training seed(s) and paired evaluation starts within each seed are "
                              f"resampled; the interval is conditional on {len(wms)} frozen world model(s) "
                              f"{[w[:12] for w in wms]} shared by these actor seeds, on the opponent and on the map pool; "
                              "it does not include world-model training variability"
                              + ("; with one actor seed it reflects only evaluation-start variability" if len(diffs) == 1 else "")),
        }
    return out


def table_rows(res: dict[str, Any]) -> list[dict[str, Any]]:
    """Flat rows for printing / LaTeX, primary (train maps) first."""
    rows = []
    for key, r in res["results"].items():
        opp = r["opponent"]["spec"] if r["opponent"]["kind"] == "scripted" else "self-play snapshot " + r["opponent"]["sha256"][:8]
        rows.append({"key": key, "role": r["role"], "opponent": opp, "maps": r["maps"]["split"], "status": r["status"],
                     "seeds": r["paired_seeds"], "difference": r.get("difference"), "ci95": r.get("ci95"),
                     "verdict": r.get("verdict"), "primary": r["maps"]["split"] == "train"})
    return sorted(rows, key=lambda x: (not x["primary"], x["role"], x["opponent"]))
