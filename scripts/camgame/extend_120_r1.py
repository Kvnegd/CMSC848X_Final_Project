"""Redesign amendment (Kevin, 2026-12-08 23:20): train every main run (Seekers and Hiders, ours and vanilla, seeds
0-2) to 120 cycles. Run once on EACH machine, after scripts/camgame/extend_hiders_r1.py, from the redesign checkout
(idempotent):

    DC_JOBS_DIR=runs/camgame/jobs_r1 DC_EXPERIMENT=redesign_r1 python scripts/camgame/extend_120_r1.py

For every main 60-cycle job a 120-cycle job resumes from its published cycle-60 snapshot on the same machine. The
60-cycle tests stay (interim analysis); the 120-cycle tests go to runs/camgame/eval/matched_<fam>_c120/. The runner
starts 120-cycle jobs only after every 30- and 60-cycle job it can run. Recipe, data and seeds are unchanged.
Ablation jobs (if any) are not extended.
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


def main() -> None:
    with J._Lock():
        m = J.load()
        ids = {j["id"] for j in m["jobs"]}
        if not any(j["id"] == "GR-hider-s0-c60" for j in m["jobs"]):
            raise SystemExit("no Hider 60-cycle jobs: run scripts/camgame/extend_hiders_r1.py first")
        added = []
        for j in list(m["jobs"]):
            if j.get("kind") != "matched" or j.get("ablation") or j.get("target_cycle") != 60:
                continue
            cid = J.job_id(j["family"], j["role"], j["seed"], 120)
            if cid in ids:
                continue
            c = copy.deepcopy(j)
            for k in ("updated", "released", "gpu"):
                c.pop(k, None)
            c.update(id=cid, target_cycle=120, resume_from=60, depends_on=j["id"], final=True, gpu=None,
                     status="pending" if j["status"] != "held" else "held",
                     eval_dir=f"runs/camgame/eval/matched_{j['family']}_c120")
            m["jobs"].append(c)
            added.append(cid)
        m.setdefault("amendments", []).append({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                               "what": "every main run to 120 cycles", "added": added})
        J.save(m)
    print(f"added {len(added)} jobs: {added}")


if __name__ == "__main__":
    main()
