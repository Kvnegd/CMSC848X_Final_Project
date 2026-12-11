"""Summarise the matched development pilots (docs/CAMGAME_AUDIT.md 9.1-9.3) into one table.

Per pilot, arm and action mode (development seeds 30,000-30,039, training-pool maps, fixed scripted opponent):
tags (primary), coverage, sightings, rounds without a sighting, first sighting, closing after a sighting, sightings
converted to a tag within 10 s, empirical action entropy; per pilot and arm, the last training cycle's entropy,
imagined vs real tag reward, imagined coverage bonus vs real exploration return, and batch tag content; and the
simulator-replay check of imagination when present. Writes runs/camgame/eval/pilot_matched_F/matched_pilot_summary.json.

    pixi run python scripts/camgame/summarize_matched_pilots.py
"""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
E = ROOT / "runs/camgame/eval/pilot_matched_F"
P = ROOT / "runs/camgame/pilot_matched_F"
D = ROOT / "runs/camgame/diagnosis/current"
PILOTS = {"seeker": ["s0", "s0_store_ent1e-3", "s0_store_ent1e-3_covkin"], "hider": ["s0_store_ent1e-3"]}


def r3(x):
    return None if x is None else round(float(x), 3)


def main() -> None:
    rows, training = [], {}
    for role, tags in PILOTS.items():
        for tag in tags:
            mfile = P / role / tag / "metrics.jsonl"
            if mfile.exists():
                last = [json.loads(x) for x in mfile.read_text().splitlines()][-1]
                training[f"{role}/{tag}"] = {
                    "cycles": last["cycle"],
                    "per_arm": {arm: {"entropy": r3(last["learner"][arm].get("actor_entropy")),
                                      "imagined_reward_per_step": r3(last["learner"][arm].get("imag_reward_mean")),
                                      "imagined_bonus_per_step": r3(last["learner"][arm].get("imag_bonus_mean")),
                                      "real_tag_rate_per_step": r3((last.get("check_on_own_rounds") or {}).get(arm, {}).get("real_tag_rate_per_step")),
                                      "real_exploration_return_per_round": r3((last.get("real_exploration_return_per_round") or {}).get(arm))}
                                for arm in ("belief", "prior")},
                    "batch_tag_content": {k: r3(v["seq_with_tag"]) for k, v in (last.get("batch_tag_content") or {}).items()}}
            for arm in ("belief", "prior"):
                for mode in ("agent", "agent_sample"):
                    name = (f"{tag}__seeker_{arm}_{mode}__scripted_medium__train_dev.json" if role == "seeker"
                            else f"hider_{tag}__hider_{arm}_{mode}__scripted_medium__train_dev.json")
                    f = E / name
                    if not f.exists():
                        continue
                    s = json.loads(f.read_text())["summary"]
                    rows.append({"role": role, "pilot": tag, "arm": arm, "actions": "greedy" if mode == "agent" else "sampled",
                                 "tags": r3(s["tags_per_round"]["mean"]), "tags_ci": [r3(v) for v in s["tags_per_round"]["ci95"]],
                                 "seeker_cells": r3(s["seeker_cells_2m"]["mean"]), "hider_cells": r3(s["hider_cells_2m"]["mean"]),
                                 "sightings": r3(s["seeker_sightings"]["mean"]), "never_saw": r3(s["rounds_seeker_never_saw_hider"]),
                                 "first_sighting_s": r3(s["seeker_first_sighting_s_median_seen"]),
                                 "closing_after_sighting": r3(s.get("seeker_closing_share_after_sighting")),
                                 "sightings_tagged_10s": r3(s.get("seeker_sightings_converted_10s")),
                                 "action_entropy": r3(s.get(f"{role}_action_entropy", {}).get("mean"))})
    refs = {}
    for name in ("ref_scripted_medium__scripted_medium__train_dev", "ref_random__scripted_medium__train_dev"):
        f = ROOT / "runs/camgame/eval/pilot_F" / f"{name}.json"
        if f.exists():
            s = json.loads(f.read_text())["summary"]
            refs[name] = {"tags": r3(s["tags_per_round"]["mean"]), "seeker_cells": r3(s["seeker_cells_2m"]["mean"]),
                          "sightings": r3(s["seeker_sightings"]["mean"])}
    f = E / "ref_hider_random__train_dev.json"
    if f.exists():
        refs["ref_scripted_seeker_vs_random_hider"] = {"tags": r3(json.loads(f.read_text())["summary"]["tags_per_round"]["mean"])}
    verify = {}
    for f in sorted(D.glob("verify_*.json")):
        v = json.loads(f.read_text())
        verify[f.stem] = {k: v[k] for k in ("starts", "starts_imagining_a_tag(peak>0.5)", "starts_with_a_real_tag",
                                            "imag_tag_reward_per_start", "real_tags_per_start", "new_cells_per_start_imagined_vs_real")}
    out = {"rows": rows, "training_last_cycle": training, "references": refs, "simulator_replay_checks": verify}
    (E / "matched_pilot_summary.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(json.dumps(r))
    print(json.dumps(training, indent=1))
    print(json.dumps(refs))
    print(json.dumps(verify, indent=1))


if __name__ == "__main__":
    main()
