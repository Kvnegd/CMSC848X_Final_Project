"""Redesign amendment (Kevin, 2026-12-08 22:40): train the Hiders to 60 cycles like the Seekers, and move four Hider
seeds to the A6000 machine. Run once on EACH machine, from the redesign checkout (idempotent):

    DC_JOBS_DIR=runs/camgame/jobs_r1 DC_EXPERIMENT=redesign_r1 python scripts/camgame/extend_hiders_r1.py

For every Hider 30-cycle job: the final test budget moves to 60 cycles (the 30-cycle job keeps its learning curves),
a 60-cycle job resumes from its published cycle-30 snapshot on the same machine, and the job is assigned to the A6000
machine for GR seed 2 and VR seeds 0-2 (none of which had started), to the A5000 for GR seeds 0-1 (whose cycle-30
files are there). Recipe, budget per cycle, data and seeds are unchanged.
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

TO_A6000 = {("GR", 2), ("VR", 0), ("VR", 1), ("VR", 2)}


def main() -> None:
    with J._Lock():
        m = J.load()
        ids = {j["id"] for j in m["jobs"]}
        added, moved = [], []
        for j in list(m["jobs"]):
            if j.get("kind") != "matched" or j["role"] != "hider" or j.get("target_cycle") != 30:
                continue
            want = "a6000" if (j["family"], j["seed"]) in TO_A6000 else "a5000"
            if j["machine"] != want:
                if j["status"] not in ("pending", "held"):
                    raise SystemExit(f"{j['id']} is {j['status']} on {j['machine']}; refusing to move it")
                j["machine"] = want
                moved.append(j["id"])
            j["final"] = False
            cid = J.job_id(j["family"], "hider", j["seed"], 60)
            if cid not in ids:
                c = copy.deepcopy(j)
                for k in ("updated", "released", "gpu"):
                    c.pop(k, None)
                c.update(id=cid, target_cycle=60, resume_from=30, depends_on=j["id"], final=True, gpu=None,
                         status="pending" if j["status"] != "held" else "held",
                         eval_dir=f"runs/camgame/eval/matched_{j['family']}_c60")
                m["jobs"].append(c)
                added.append(cid)
        m.setdefault("amendments", []).append({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                               "what": "Hiders to 60 cycles; GR s2 and VR s0-2 Hiders on the A6000 machine",
                                               "added": added, "moved": moved})
        J.save(m)
    print(f"added {len(added)} jobs: {added}; moved to their machine: {moved}")


if __name__ == "__main__":
    main()
