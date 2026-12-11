"""Summarise the development pilot (docs/CAMGAME_AUDIT.md section 8) and apply its pre-registered rules.

Reads the pilot evaluations (development seeds, training-pool maps; `runs/camgame/eval/pilot_F/`) and training logs
(`runs/camgame/pilot_F/seeker/ent*/{belief,prior}_s0/metrics.jsonl`), prints one row per (entropy, arm, action mode)
and writes `runs/camgame/eval/pilot_F/pilot_summary.json` with the selected entropy and the "still failing" verdict.

    pixi run python scripts/camgame/summarize_pilot.py
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
E = ROOT / "runs/camgame/eval/pilot_F"
P = ROOT / "runs/camgame/pilot_F/seeker"
ENTS = ("3e-4", "1e-3")


def row(ent: str, arm: str, mode: str) -> dict | None:
    f = E / f"seeker_{arm}_ent{ent}_{mode}__scripted_medium__train_dev.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    s = d["summary"]
    tr = [json.loads(x) for x in (P / f"ent{ent}" / f"{arm}_s0" / "metrics.jsonl").read_text().splitlines()]
    last = tr[-1].get("learner", {})
    return {"entropy_bonus": ent, "arm": arm, "actions": "greedy" if mode == "agent" else "sampled",
            "tags": s["tags_per_round"]["mean"], "tags_ci": s["tags_per_round"]["ci95"],
            "cells_2m": s["seeker_cells_2m"]["mean"], "sightings": s["seeker_sightings"]["mean"],
            "never_saw": s["rounds_seeker_never_saw_hider"], "first_sighting_s": s["seeker_first_sighting_s_median_seen"],
            "eval_action_entropy": s["seeker_action_entropy"]["mean"],
            "train_entropy_last": last.get("actor_entropy"), "train_imag_reward_last": last.get("imag_reward_mean"),
            "train_cycles": tr[-1]["cycle"]}


def main() -> None:
    rows = [r for e in ENTS for a in ("belief", "prior") for m in ("agent", "agent_sample") if (r := row(e, a, m))]
    ref = {s: json.loads((E / f"ref_{s}__scripted_medium__train_dev.json").read_text())["summary"] for s in ("scripted_medium", "random")}
    for r in rows:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
    for s, v in ref.items():
        print(s, "tags", v["tags_per_round"]["mean"], "cells", v["seeker_cells_2m"]["mean"], "sightings", v["seeker_sightings"]["mean"])
    avg = {e: {k: float(np.mean([r[k] for r in rows if r["entropy_bonus"] == e])) for k in ("tags", "cells_2m", "sightings")}
           for e in ENTS if any(r["entropy_bonus"] == e for r in rows)}
    out = {"rows": rows, "reference": {s: {"tags": v["tags_per_round"]["mean"], "cells_2m": v["seeker_cells_2m"]["mean"],
                                           "sightings": v["seeker_sightings"]["mean"]} for s, v in ref.items()},
           "averages_over_arms_and_modes": avg}
    if len(avg) == 2:
        hi, lo = avg["1e-3"], avg["3e-4"]
        sel = "1e-3" if (hi["cells_2m"] > lo["cells_2m"] and hi["sightings"] > lo["sightings"] and hi["tags"] >= lo["tags"]) else "3e-4"
        sc = out["reference"]["scripted_medium"]
        failing = all(r["tags"] < 0.3 and r["cells_2m"] < 0.5 * sc["cells_2m"] for r in rows if r["entropy_bonus"] == sel)
        out.update({"selected_entropy_bonus": sel, "still_failing": failing,
                    "rule": "docs/CAMGAME_AUDIT.md section 8 (fixed before the pilot)"})
        print("selected", sel, "still failing", failing)
    (E / "pilot_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
