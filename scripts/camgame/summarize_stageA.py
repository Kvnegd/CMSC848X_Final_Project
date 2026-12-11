"""Stage A checkpoint table and selection (docs/CAMGAME_AUDIT.md 10.3), from the development-split diagnoses in
runs/camgame/diagnosis/stageA/<role>_ckpt_<u>.json (and <role>_u12000_start.json, the starting point).

Selection: the checkpoint with the best (lowest) seen-then-lost log score (nll) whose reward-head tag vs near-miss AUC
is within 0.02 of the best AUC among the checkpoints. Writes runs/camgame/diagnosis/stageA/<role>_selection.json.

    python scripts/camgame/summarize_stageA.py seeker
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = ROOT / "runs/camgame/diagnosis/stageA"


def row(path: pathlib.Path) -> dict:
    d = json.loads(path.read_text())
    m = d["localization"]["model"]
    g = lambda k, s: m[s][k]["mean"]  # noqa: E731
    out = {"file": path.name, "update": 12000 if "start" in path.name else int(path.stem.split("_")[-1]),
           "lost_err_m": g("err_mean_m", "seen_then_lost"), "lost_nll": g("nll", "seen_then_lost"),
           "lost_hdr90_hit": g("hdr90_hit", "seen_then_lost"), "visible_err_m": g("err_mean_m", "visible"),
           "never_err_m": g("err_mean_m", "never_seen"), "reward_auc_tag_vs_near": d["reward_head"]["auc_tag_vs_near_miss"],
           "reward_at_tags": d["reward_head"]["role_signed_prediction"]["tag"]["mean"],
           "reward_at_near": d["reward_head"]["role_signed_prediction"]["near"]["mean"]}
    if "exposure_head" in d:
        out.update({"exposure_auc": d["exposure_head"]["auc"], "exposure_brier": d["exposure_head"]["brier"],
                    "exposure_brier_base": d["exposure_head"]["brier_base_rate"]})
    if "multi_step_belief_err_m" in d:
        ms = d["multi_step_belief_err_m"]
        out.update({f"open_loop_err_{h}": ms[h]["imagined"] for h in ("5", "15")})
        out.update({f"posterior_err_{h}": ms[h]["posterior"] for h in ("15",)})
    return out


def main() -> None:
    role = sys.argv[1]
    rows = sorted((row(p) for p in D.glob(f"{role}_*.json") if not p.name.endswith("selection.json")), key=lambda r: r["update"])
    keys = list(rows[0].keys())
    for r in rows:
        print("  ".join(f"{k}={r[k]:.3f}" if isinstance(r.get(k), float) else f"{k}={r.get(k)}" for k in keys))
    cand = [r for r in rows if "start" not in r["file"]]
    if not cand:
        return
    best_auc = max(r["reward_auc_tag_vs_near"] or 0 for r in cand)
    ok = [r for r in cand if (r["reward_auc_tag_vs_near"] or 0) >= best_auc - 0.02]
    pick = min(ok, key=lambda r: r["lost_nll"])
    sel = {"role": role, "selected": pick, "rule": "lowest dev seen-then-lost nll with reward AUC within 0.02 of the best",
           "checkpoint": f"runs/camgame/tracker_A/{role}_s0/ckpt_{pick['update']}.pt", "rows": rows}
    (D / f"{role}_selection.json").write_text(json.dumps(sel, indent=1))
    print("selected:", sel["checkpoint"])


if __name__ == "__main__":
    main()
