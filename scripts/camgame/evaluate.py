"""Evaluate a Seeker controller against a Hider controller on paired starts (docs/CAMGAME.md step 6).

Every evaluation plays the same rounds (seeds EVAL_SEED0 + i, identical spawns for every matchup), so
two controllers of one role can be compared round by round against the same opponent.

    pixi run python scripts/camgame/evaluate.py --seeker agent:runs/.../latest_seeker.pt --hider scripted_medium \
        --rounds 200 --out runs/camgame/eval/<name>.json

Specs: ``scripted_{easy,medium,hard}``, ``lastseen_cam`` (camera-only reference), ``random``,
``agent:<checkpoint>`` (greedy actions; ``agent_sample:<checkpoint>`` samples).

Learned sides are built exactly as they were trained: role, actor input (``belief`` or ``prior``) and model
config come from each checkpoint's own metadata and its run's ``run_meta.json``
(``dreamer/camgame_provenance.py``); conflicting or missing provenance stops the evaluation. For older
artifacts without enough provenance, give a per-checkpoint override after checking how it was trained::

    --override runs/camgame/arms/seeker/prior_s0/final.pt:actor_input=prior[,role=seeker][,configs=camgame+small]

The output JSON records, per learned side, the checkpoint path and sha256, the resolved role and actor input,
where each came from, the training seed and the frozen world model. Metrics per round: distinct
tags, the Hider's tag-free intervals (last one censored), the Seeker's loss-of-sight episodes ending in
reacquisition / tag / timeout, and the escape statistics after each tag; means with round-bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

import numpy as np


def _maps(spec: str) -> tuple[str, ...]:
    from hideseek.camgame.maps import pools

    return tuple(pools()[spec]) if spec in ("train", "heldout", "web") else (spec,)

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame import metrics as M  # noqa: E402
from hideseek.camgame.core import CamGameConfig  # noqa: E402
from hideseek.camgame.vecenv import VecCamGame  # noqa: E402


def boot_ci(values: list[float], n: int = 2000, seed: int = 0) -> dict:
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(v.size, size=(n, v.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(v.mean()), "ci95": [float(lo), float(hi)], "n": int(v.size)}


def round_metrics(rec: dict, freeze_steps: int) -> dict:
    sight = M.sight_episodes(rec, C.SEEKER)
    tfi = M.tag_free_intervals(rec)
    esc = M.escapes(rec, freeze_steps)
    return {
        "tags": M.tags_in(rec),
        "tag_free_steps_mean": float(np.mean([x["steps"] for x in tfi])),
        "first_tag_step": next((x["steps"] for x in tfi if not x["censored"]), None),
        "sight_losses": len(sight),
        "sight_reacquired": sum(e["end"] == "reacquired" for e in sight),
        "sight_tag": sum(e["end"] == "tag" for e in sight),
        "sight_timeout": sum(e["end"] == "timeout" for e in sight),
        "sight_steps_mean": float(np.mean([e["steps"] for e in sight])) if sight else None,
        "escapes_covered_at_release": [e["covered_at_release"] for e in esc if e["release"] is not None],
        "seeker_in_view_frac": float(rec["in_view"][:, 0].mean()),
        "hider_in_view_frac": float(rec["in_view"][:, 1].mean()),
        **search_metrics(rec),
    }


def search_metrics(rec: dict) -> dict:
    """Search behaviour per round: distinct 2 m cells each body entered (coverage), the first step at which each
    role saw the other (None if never), and the number of separate sightings (in-view onsets)."""
    out = {}
    for r, name in enumerate(("seeker", "hider")):
        xy = np.asarray(rec["pose"])[:, r, :2]
        out[f"{name}_cells_2m"] = int(len({(int(a), int(b)) for a, b in np.floor(xy / 2.0)}))
        iv = np.asarray(rec["in_view"])[:, r].astype(int)
        hit = np.flatnonzero(iv)
        out[f"{name}_first_sighting_step"] = int(hit[0]) if hit.size else None
        out[f"{name}_sightings"] = int((np.diff(np.r_[0, iv]) == 1).sum())
    # Seeker pursuit after each sighting onset: share of the next 15 steps (3 s, Seeker not frozen) in which the
    # centre distance fell, and whether a tag followed within 50 steps (10 s)
    pose = np.asarray(rec["pose"])
    d = np.linalg.norm(pose[:, 0, :2] - pose[:, 1, :2], axis=-1)
    iv = np.asarray(rec["in_view"])[:, 0].astype(int)
    tag = np.asarray(rec["tag"]).astype(bool)
    frz = np.asarray(rec["freeze"])
    closing, converted = [], []
    for s in np.flatnonzero(np.diff(np.r_[0, iv]) == 1):
        w = [t for t in range(s + 1, min(s + 16, len(d))) if frz[t - 1] == 0]
        if w:
            closing.append(float(np.mean([d[t] < d[t - 1] for t in w])))
        converted.append(bool(tag[s + 1:s + 51].any()))
    out["seeker_closing_share_after_sighting"] = float(np.mean(closing)) if closing else None
    out["seeker_sightings_tagged_within_10s"] = int(sum(converted))
    return out


def action_entropy(actions: np.ndarray) -> float:
    """Empirical entropy (nats) of a round's action counts (27 actions; max log 27 = 3.30)."""
    a = actions[actions >= 0]
    p = np.bincount(a, minlength=C.NUM_ACTIONS) / max(a.size, 1)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def load_side(spec: str, role: int, overrides: dict[str, dict[str, str]] | None = None, device: str | None = None):
    """``(key, sample, agent, provenance)`` for a learned spec (``agent:`` / ``agent_sample:``), else
    ``(spec, False, None, None)``. The agent is built from the checkpoint's own provenance, never a default."""
    from dreamer.camgame_provenance import load_agent, resolve

    if not spec.startswith(("agent:", "agent_sample:")):
        return spec, False, None, None
    kind, path = spec.split(":", 1)
    if not path.endswith(".pt"):
        raise ValueError(f"checkpoint path must end in .pt: {path}")
    full = pathlib.Path(path) if pathlib.Path(path).is_absolute() else ROOT / path
    ov = (overrides or {}).get(path) or (overrides or {}).get(str(full))
    prov = resolve(full, expect_role=C.ROLE_NAMES[role], override=ov, root=ROOT)
    agent = load_agent(prov, **({"device": device} if device else {}))
    return path, kind == "agent_sample", agent, prov


def evaluate(seeker: str, hider: str, rounds: int = 200, seed0: int = C.EVAL_SEED0, envs: int = 20, workers: int = 10,
             round_steps: int = C.ROUND_STEPS, maps: str = "heldout", overrides: list[str] | tuple[str, ...] = (),
             device: str | None = None, on_load=None) -> dict:
    """Play ``rounds`` paired-start rounds of ``seeker`` vs ``hider`` and return the evaluation record.
    ``on_load(role, agent, provenance)`` is called for every learned side after loading (tests hook it)."""
    import torch

    from dreamer.camgame_provenance import parse_override
    from dreamer.camgame_selfplay import AgentController, collect_round, round_record

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True, cwd=ROOT).strip())
    ov = dict(parse_override(o) for o in overrides)
    torch.manual_seed(0)
    sides = []
    for role, spec in ((C.SEEKER, seeker), (C.HIDER, hider)):
        key, sample, agent, prov = load_side(spec, role, ov, device)
        if agent is not None and on_load is not None:
            on_load(role, agent, prov)
        sides.append((key, sample, agent, prov))
    game = CamGameConfig(round_steps=round_steps, layouts=_maps(maps))
    vec = VecCamGame(envs, workers, game)
    per_round = []
    t0 = time.time()
    seeds = [seed0 + i for i in range(rounds)]
    try:
        for b in range(0, rounds, envs):
            bs = seeds[b:b + envs]
            n = len(bs)
            batch_seeds = bs + [bs[-1]] * (envs - n)
            # learned sides are passed as their checkpoint path (*.pt), scripted ones as their spec
            specs = [(sides[0][0], sides[1][0])] * envs
            controllers = []
            for role, (key, sample, agent, _) in enumerate(sides):
                if agent is not None:
                    c = AgentController(agent, role, key, training=sample)
                    c.start(np.arange(envs))
                    controllers.append(c)
            buf = collect_round(vec, batch_seeds, specs, controllers)
            for e in range(n):
                rec = round_record(buf, e)
                ent = {f"{C.ROLE_NAMES[r]}_action_entropy": action_entropy(buf["action"][e, 1:, r].astype(np.int64))
                       for r in range(2) if sides[r][2] is not None}
                per_round.append({"seed": bs[e], "layout": str(buf["layout"][e]), **round_metrics(rec, game.freeze_steps), **ent})
    finally:
        vec.close()
    covered = [x for r in per_round for x in r["escapes_covered_at_release"]]
    summary = {
        "tags_per_round": boot_ci([r["tags"] for r in per_round]),
        "zero_tag_rounds": float(np.mean([r["tags"] == 0 for r in per_round])),
        "tag_free_steps_mean": boot_ci([r["tag_free_steps_mean"] for r in per_round]),
        "sight_losses_per_round": boot_ci([r["sight_losses"] for r in per_round]),
        "sight_end_shares": {k: float(sum(r[f"sight_{k}"] for r in per_round) / max(1, sum(r["sight_losses"] for r in per_round)))
                             for k in ("reacquired", "tag", "timeout")},
        "sight_steps_mean": boot_ci([r["sight_steps_mean"] for r in per_round if r["sight_steps_mean"] is not None]),
        "hider_covered_at_release": float(np.mean(covered)) if covered else None,
        "seeker_in_view_frac": boot_ci([r["seeker_in_view_frac"] for r in per_round]),
        "seeker_cells_2m": boot_ci([r["seeker_cells_2m"] for r in per_round]),
        "hider_cells_2m": boot_ci([r["hider_cells_2m"] for r in per_round]),
        "seeker_sightings": boot_ci([r["seeker_sightings"] for r in per_round]),
        "rounds_seeker_never_saw_hider": float(np.mean([r["seeker_first_sighting_step"] is None for r in per_round])),
        "seeker_closing_share_after_sighting": (float(np.mean([r["seeker_closing_share_after_sighting"] for r in per_round
                                                               if r["seeker_closing_share_after_sighting"] is not None]))
                                                if any(r["seeker_closing_share_after_sighting"] is not None for r in per_round) else None),
        "seeker_sightings_converted_10s": (float(sum(r["seeker_sightings_tagged_within_10s"] for r in per_round))
                                           / max(1, sum(r["seeker_sightings"] for r in per_round))),
        "seeker_first_sighting_s_median_seen": (float(np.median([r["seeker_first_sighting_step"] for r in per_round
                                                                 if r["seeker_first_sighting_step"] is not None])) * C.DT
                                                if any(r["seeker_first_sighting_step"] is not None for r in per_round) else None),
        **{f"{n}_action_entropy": boot_ci([r[f"{n}_action_entropy"] for r in per_round])
           for n in ("seeker", "hider") if per_round and f"{n}_action_entropy" in per_round[0]},
    }
    learned = {C.ROLE_NAMES[r]: {**prov.to_json(), "sampled_actions": sample}
               for r, (_, sample, _, prov) in enumerate(sides) if prov is not None}
    return {
        "schema": 2, "seeker": seeker, "hider": hider, "rounds": rounds, "seeds": [seeds[0], seeds[-1]], "maps": maps,
        "map_pool": list(game.layouts), "game": dict(game.__dict__), "commit": commit, "dirty": dirty,
        "learned": learned, "overrides": {k: v for k, v in ov.items()},
        "wall_s": round(time.time() - t0, 1), "summary": summary, "per_round": per_round,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeker", required=True)
    ap.add_argument("--hider", required=True)
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=C.EVAL_SEED0)
    ap.add_argument("--envs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default=None, help="Inference device override, e.g. cpu; default uses checkpoint configuration")
    ap.add_argument("--override", action="append", default=[],
                    help="PATH:actor_input=belief|prior[,role=seeker|hider][,configs=a+b] for a checkpoint without enough provenance")
    ap.add_argument("--round-steps", type=int, default=C.ROUND_STEPS, help="shorter rounds for smoke tests only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", required=True, help="map pool: train (pre-registered primary) / heldout (secondary) / web, or one layout")
    a = ap.parse_args()
    out = evaluate(a.seeker, a.hider, rounds=a.rounds, seed0=a.seed0, envs=a.envs, workers=a.workers,
                   round_steps=a.round_steps, maps=a.maps, overrides=a.override, device=a.device)
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")  # written then renamed: a reader never sees a partial file (review RD-18)
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(p)
    print(json.dumps({"seeker": a.seeker, "hider": a.hider, **out["summary"]["tags_per_round"], "wall_s": out["wall_s"],
                      "learned": {r: {k: v[k] for k in ("role", "actor_input", "sha256")} for r, v in out["learned"].items()}}))


if __name__ == "__main__":
    main()
