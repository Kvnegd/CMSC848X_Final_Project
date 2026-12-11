"""Redesign ablations (Kevin, 2026-12-08 23:10): one training seed per family, 60 cycles like the main runs, on the
A6000 machine after its main jobs. Run once on EACH machine, from the redesign checkout (idempotent):

    DC_JOBS_DIR=runs/camgame/jobs_r1 DC_EXPERIMENT=redesign_r1 python scripts/camgame/add_ablations_r1.py

* nocov: the Seeker without the coverage (exploration) bonus; everything else as the main Seeker runs.
* nopen: the Hider without the exposure penalty (the exposure head still trains, so only the reward changes).

Training seed 10 (not 0-2), so no file name collides with a main run; evaluation uses the same 200 test starts. Their
final tests go to runs/camgame/eval/matched_<fam>_c60_abl<kind>/ (picked up by the results relay). The 30-cycle jobs
wait for the last main job of their role on the A6000 machine, so the main comparison finishes first.
"""

from __future__ import annotations

import copy
import os
import sys
import time

os.environ.setdefault("DC_JOBS_DIR", "runs/camgame/jobs_r1")
os.environ.setdefault("DC_EXPERIMENT", "redesign_r1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import jobs as J  # noqa: E402

SEED = 10
ABL = {"seeker": ("nocov", {"GR": "camgame recipe_v3 ent_1e3 exposure",
                            "VR": "camgame recipe_v3 ent_1e3 exposure probe_belief"}, "VR-seeker-s2-c60"),
       "hider": ("nopen", {"GR": "camgame recipe_v3 ent_1e3 exposure",
                           "VR": "camgame recipe_v3 ent_1e3 exposure probe_belief"}, "VR-hider-s2-c60")}


def main() -> None:
    with J._Lock():
        m = J.load()
        byid = {j["id"]: j for j in m["jobs"]}
        added = []
        for role, (kind, cfg, gate) in ABL.items():
            if gate not in byid:
                raise SystemExit(f"{gate} missing: run scripts/camgame/extend_hiders_r1.py first")
            for fam in ("GR", "VR"):
                for t in (30, 60):
                    jid = f"{fam}-{role}-{kind}-s{SEED}-c{t}"
                    if jid in byid:
                        continue
                    base = byid[J.job_id(fam, role, 0, t)]
                    c = copy.deepcopy(base)
                    for k in ("updated", "released", "gpu"):
                        c.pop(k, None)
                    c.update(id=jid, seed=SEED, configs=cfg[fam], ablation=kind, machine="a6000", status="pending", gpu=None,
                             logdir=f"runs/camgame/ablation_r1/{kind}/{fam}/{role}/s{SEED}",
                             eval_dir=f"runs/camgame/eval/matched_{fam}_c{t}_abl{kind}", final=(t == 60),
                             target_cycle=t, resume_from=30 if t == 60 else None,
                             depends_on=f"{fam}-{role}-{kind}-s{SEED}-c30" if t == 60 else gate)
                    m["jobs"].append(c)
                    byid[jid] = c
                    added.append(jid)
        m.setdefault("amendments", []).append({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                               "what": "ablations nocov (Seeker) and nopen (Hider), seed 10, 60 cycles, A6000",
                                               "added": added})
        J.save(m)
    print(f"added {len(added)} jobs: {added}")


if __name__ == "__main__":
    main()
