"""Actual training budget per role and condition (docs/CAMGAME_AUDIT.md 10.7), from run metadata and metrics.

Matched runs (runs/camgame/matched_<TAG>/<role>/s<seed>): fresh environment transitions per actor (its own rounds), the
shared world model's updates, each actor's actor and critic updates (one critic update per actor update in NM512's
imagination step), replay composition, effective replay ratios, imagination horizon and start counts, wall time per
cycle and the remaining runtime estimate. Trackers: unique scripted transitions and updates.

    python scripts/camgame/budget_audit.py G
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def matched(tag: str) -> list[dict]:
    rows = []
    for d in sorted((ROOT / f"runs/camgame/matched_{tag}").glob("*/s*")):
        meta_p = d / "belief" / "run_meta.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        a = meta["args"]
        m = [json.loads(l) for l in open(d / "metrics.jsonl")] if (d / "metrics.jsonl").exists() else []
        T = meta["game"]["round_steps"]
        half = a["envs"] // 2
        cyc_done = len(m)
        upd_cycles = max(0, cyc_done - 1)  # the first cycle only fills the replays
        n = meta["updates_per_cycle"]
        B, L = meta["config"]["batch_size"], meta["config"]["batch_length"]
        walls = [r["collect_s"] + r["update_s"] for r in m[1:]]
        per = sum(walls[-5:]) / len(walls[-5:]) if walls else None
        starts = [r["learner"]["belief"].get("imag_starts") for r in m if r.get("learner", {}).get("belief", {}).get("imag_starts")]
        rows.append({
            "run": str(d.relative_to(ROOT)), "cycles_done": cyc_done, "cycles_planned": a["cycles"],
            "fresh_transitions_per_actor": cyc_done * half * T,
            "fresh_transitions_per_actor_at_planned": a["cycles"] * half * T,
            "world_model_updates": upd_cycles * n["world_model"], "actor_updates_per_arm": upd_cycles * n["actor_per_arm"],
            "critic_updates_per_arm": upd_cycles * n["actor_per_arm"],
            "batch": [B, L], "replayed_steps_per_update": B * L,
            "wm_batch": "1/2 scripted store (200 rounds), 1/4 belief arm, 1/4 uniform arm",
            "actor_batch": "1/2 own rounds, 1/2 scripted store",
            "replay_ratio_pooled": round(n["world_model"] * B * L / (a["envs"] * (T + 1)), 1),
            "wm_replay_ratio_on_own_data_per_arm": round(n["world_model"] * (B // 4) * L / (half * (T + 1)), 1),
            "actor_replay_ratio_on_own_data": round(n["actor_per_arm"] * (B // 2) * L / (half * (T + 1)), 1),
            "imagination_horizon": meta["config"].get("imag_horizon"),
            "imagination_starts_per_update": round(sum(starts) / len(starts), 0) if starts else None,
            "wall_s_per_cycle_recent": round(per, 0) if per else None,
            "remaining_h": round((a["cycles"] - cyc_done) * per / 3600, 2) if per else None,
        })
    return rows


def trackers() -> list[dict]:
    rows = []
    for d in sorted((ROOT / "runs/camgame").glob("tracker_[FAV]*/*_s0")):
        rm = d / "run_meta.json"
        if not rm.exists():
            continue
        meta = json.loads(rm.read_text())
        m = [json.loads(l) for l in open(d / "metrics.jsonl")] if (d / "metrics.jsonl").exists() else []
        rows.append({"run": str(d.relative_to(ROOT)), "train_rounds": meta.get("train_rounds"),
                     "unique_scripted_transitions": (meta.get("train_rounds") or 0) * 450,
                     "updates_to": m[-1]["update"] if m else None, "start_update": meta.get("start_update", 0),
                     "configs": meta["config"].get("exposure_head"), "belief_grad": meta["config"].get("belief_grad")})
    return rows


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "G"
    print(json.dumps({"matched": matched(tag), "trackers": trackers()}, indent=1))
