"""World-model diagnosis on fixed recorded rounds (no training, no new data).

For one checkpoint (built from its own provenance) and one recorded split, filtering each round with the
role's OWN observations and actions only:

1. **Localization** by history type (never seen / visible / seen then lost, and time since sighting) for the
   model and, on identical steps, the uniform prior, the optimistic exact-last-sighting baseline and the
   camera-only last-detection baseline (current renderer only).
2. **Reward head.** Role-signed predicted reward (Seeker +, Hider -) at true tag steps, matched near-misses
   (armed, centres within ``--near`` m, no tag within 3 steps) and ordinary steps; AUCs. From the posterior
   ``k`` steps before each tag (and before each near-miss) the prior is rolled forward open-loop with the
   recorded ego actions; we report whether the imagined reward peaks above 0.5 and at the right step.
3. **Finite horizon.** The continuation head's prediction (replay supplies ``is_terminal = 0`` everywhere, so
   it learns "never ends"), and, for checkpoints with a trained critic, the value against steps left compared
   with the realised discounted return to the end of the round.

    pixi run python scripts/camgame/diagnose_world_model.py --ckpt runs/camgame/tracker_F/seeker_s0/ckpt_12000.pt \
        --data runs/camgame/chases/v6/heldout --out runs/camgame/diagnosis/current/tracker_F_seeker_heldout.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import belief_eval as BE  # noqa: E402
from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.grid import map_image, walkable_mask  # noqa: E402


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """P(score of a random positive > random negative), ties counted half."""
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    avg = (cum - (counts - 1) / 2.0)[inv]  # average rank of ties
    return float((avg[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def q(a, ps=(5, 25, 50, 75, 95)):
    a = np.asarray(a, float)
    return [round(float(v), 3) for v in np.percentile(a, ps)] if a.size else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="a recorded split directory (round_*.npz)")
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--near", type=float, default=1.6, help="m, centre distance of a near-miss")
    ap.add_argument("--horizon", type=int, default=10, help="open-loop imagination steps")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--opp-speed", type=float, required=True,
                    help="m/s, the opponent's top speed in the game the data was recorded in (baselines widen at it): "
                         "current game Hider 2.85 / Seeker 3.0, previous game Hider 1.0 / Seeker 1.15")
    ap.add_argument("--camera-baseline", action="store_true", help="also score the camera-only baseline (cylinder renderer data only)")
    a = ap.parse_args()
    import torch

    from dreamer.camgame_provenance import load_agent, resolve

    torch.set_num_threads(a.threads)
    prov = resolve(ROOT / a.ckpt, root=ROOT)
    agent = load_agent(prov, device=a.device)
    role = C.ROLE_NAMES.index(prov.role)
    sign = 1.0 if role == C.SEEKER else -1.0
    gamma = float(agent._config.discount)
    wm = agent._wm
    files = sorted(pathlib.Path(ROOT / a.data).glob("round_*.npz"), key=lambda p: int(p.stem.split("_")[1]))[:a.rounds]
    T1 = len(BE.load_round(files[0])["tag"])  # rounds are streamed 4 at a time (memory)
    t0 = time.time()
    scored = {"model": [], "uniform": [], "last_seen": [], "camera": []}
    cls = {"tag": [], "near": [], "ordinary": []}
    imag = {"tag": {k: [] for k in range(1, 9)}, "near": []}
    cont_all, cont_last, value_rows = [], [], []
    expo = {"p": [], "y": []}  # exposure head: predicted P(opponent's camera shows me) vs the simulator's flag
    multi = {h: {"imagined": [], "posterior": [], "frozen": []} for h in (1, 5, 10, 15)}  # open-loop belief error (m)
    from hideseek.camgame.grid import cell_centers

    centers = cell_centers()
    vis_by_dist = {k: [] for k in ("0-3", "3-6", "6-10", "10+")}  # visible opponent: belief mean error (m) by distance
    has_critic = prov.run_kind in ("selfplay", "arm")
    for i in range(0, len(files), 4):
        part = [BE.load_round(f) for f in files[i:i + 4]]
        n = len(part)
        act = np.stack([r["action"][:, role] for r in part]).astype(np.int64)
        onehot = np.zeros(act.shape + (C.NUM_ACTIONS,), np.float32)
        valid = act >= 0
        valid[:, 0] = False
        onehot[valid, act[valid]] = 1.0
        lays = [BE.rec_layout(r) for r in part]
        is_first = np.zeros((n, T1), np.float32)
        is_first[:, 0] = 1.0
        batch = {"image": np.stack([r["image"][:, role] for r in part]),
                 "map": np.stack([np.broadcast_to(map_image(l), (T1,) + map_image(l).shape) for l in lays]),
                 "pose": np.stack([r["obs_pose"][:, role] for r in part]), "clock": np.stack([r["clock"] for r in part]),
                 "action": onehot, "is_first": is_first, "is_terminal": np.zeros((n, T1), np.float32)}
        torch.manual_seed(i)
        with torch.no_grad():
            data = wm.preprocess(batch)
            post, _ = wm.dynamics.observe(wm.encoder(data), data["action"], data["is_first"])
            feat = wm.dynamics.get_feat(post)
            mask = torch.as_tensor(np.stack([walkable_mask(l) for l in lays]).astype(np.float32)[:, None, :], device=feat.device)
            probs = torch.softmax(wm.belief_logits(feat, mask), -1).cpu().numpy()
            rhat = wm.heads["reward"](feat).mode()[..., 0].cpu().numpy() * sign
            cont = wm.heads["cont"](feat).mean[..., 0].cpu().numpy()
            value = agent._task_behavior.value(feat).mode()[..., 0].cpu().numpy() * sign if has_critic else None
            pexp = torch.sigmoid(wm.heads["exposure"](feat)).cpu().numpy() if "exposure" in wm.heads else None
            for j, r in enumerate(part):
                scored["model"].append(BE.score(probs[j], r, role))
                scored["uniform"].append(BE.score(BE.uniform_beliefs(r), r, role))
                scored["last_seen"].append(BE.score(BE.last_seen_beliefs(r, role, speed=a.opp_speed), r, role))
                if a.camera_baseline:
                    scored["camera"].append(BE.score(BE.camera_last_seen_beliefs(r, role, speed=a.opp_speed), r, role))
                tag = np.asarray(r["tag"]).astype(bool)
                tag_t = np.flatnonzero(tag)
                near_tag = np.zeros(T1, bool)
                for t in tag_t:
                    near_tag[max(0, t - 3):t + 4] = True
                armed = np.asarray(r["armed"]).astype(bool) if "armed" in r else np.ones(T1, bool)
                # armed before the step (armed[t] is recorded after it): a tag was possible on the transition into t (RD-15)
                armed_before = np.r_[True, armed[:-1]]
                near = (~near_tag) & armed_before & (np.asarray(r["dist"]) <= a.near)
                near[0] = False
                ordinary = ~near_tag & ~near
                ordinary[0] = False
                cls["tag"] += list(rhat[j, tag])
                cls["near"] += list(rhat[j, near])
                cls["ordinary"] += list(rhat[j, ordinary])
                if pexp is not None:
                    expo["p"] += list(pexp[j, 1:])
                    expo["y"] += list(np.asarray(r["in_view"])[1:, 1 - role].astype(float))
                # multi-step: belief after h imagined steps (recorded ego actions, no observations) vs the posterior
                # belief at the same step (with observations) and the belief frozen at the start
                opp_xy = np.asarray(r["pose"])[:, 1 - role, :2]
                vis = np.asarray(r["in_view"])[:, role].astype(bool)
                dd = np.asarray(r["dist"])
                e_all = np.linalg.norm(probs[j] @ centers - opp_xy, axis=1)
                for k, (lo, hi) in zip(vis_by_dist, ((0, 3), (3, 6), (6, 10), (10, 1e9))):
                    sel = vis & (dd >= lo) & (dd < hi)
                    vis_by_dist[k] += list(e_all[sel])
                rng_m = np.random.default_rng(1000 + i + j)
                for s0 in rng_m.choice(np.arange(20, T1 - 16), size=6, replace=False):
                    st = {kk: v[j:j + 1, s0] for kk, v in post.items()}

                    def err(pr, t):
                        return float(np.sum(pr * np.linalg.norm(centers - opp_xy[t], axis=1)))
                    for h in range(1, 16):
                        st = wm.dynamics.img_step(st, data["action"][j:j + 1, s0 + h])
                        if h in multi:
                            pi = torch.softmax(wm.belief_logits(wm.dynamics.get_feat(st), mask[j:j + 1, 0]), -1)[0].cpu().numpy()
                            multi[h]["imagined"].append(err(pi, s0 + h))
                            multi[h]["posterior"].append(err(probs[j, s0 + h], s0 + h))
                            multi[h]["frozen"].append(err(probs[j, s0], s0 + h))
                cont_all += list(cont[j, 1:])
                cont_last.append(float(cont[j, -1]))
                if value is not None:
                    rew = np.asarray(r["reward"])[:, role].astype(float) * sign
                    G = np.zeros(T1)
                    for t in range(T1 - 2, -1, -1):
                        G[t] = rew[t + 1] + gamma * G[t + 1]
                    for t in range(1, T1):
                        value_rows.append((T1 - 1 - t, float(value[j, t]), float(G[t])))
                # open-loop imagination with the recorded ego actions
                starts = [(t - k, "tag", k) for t in tag_t for k in range(1, 9) if t - k >= 1]
                # imagination near-miss starts: no tag anywhere in the imagined horizon
                clean = np.array([not tag[s + 1:s + a.horizon + 1].any() for s in range(T1)])
                near_idx = np.flatnonzero(near & clean)
                rng = np.random.default_rng(i + j)
                if near_idx.size:
                    starts += [(int(s), "near", 0) for s in rng.choice(near_idx, size=min(10, near_idx.size), replace=False)
                               if s + a.horizon < T1]
                for s, kind, k in starts:
                    state = {kk: v[j:j + 1, s] for kk, v in post.items()}
                    preds = []
                    for h in range(1, a.horizon + 1):
                        if s + h >= T1:
                            break
                        state = wm.dynamics.img_step(state, data["action"][j:j + 1, s + h])
                        preds.append(float(wm.heads["reward"](wm.dynamics.get_feat(state)).mode()[0, 0]) * sign)
                    if not preds:
                        continue
                    pk = int(np.argmax(preds)) + 1
                    if kind == "tag":
                        imag["tag"][k].append((max(preds), pk, preds[k - 1] if k <= len(preds) else None))
                    else:
                        imag["near"].append(max(preds))
    res = {
        "checkpoint": prov.to_json(), "data": a.data, "rounds": len(files), "role": prov.role,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True, cwd=ROOT).strip()),
        "localization": {k: BE.summarize(v, n_boot=300) for k, v in scored.items() if v},
        "reward_head": {
            "role_signed_prediction": {k: {"n": len(v), "mean": float(np.mean(v)) if v else None, "q5_25_50_75_95": q(v)} for k, v in cls.items()},
            "auc_tag_vs_near_miss": auc(np.array(cls["tag"]), np.array(cls["near"])),
            "auc_tag_vs_ordinary": auc(np.array(cls["tag"]), np.array(cls["ordinary"])),
            "near_miss_definition": f"armed before the step, centre distance <= {a.near} m after it, no tag within 3 steps",
            "opponent_speed_for_baselines": a.opp_speed,
        },
        "imagination": {
            "from_k_steps_before_tag": {str(k): {"n": len(v), "peak_over_0.5": float(np.mean([x[0] > 0.5 for x in v])) if v else None,
                                                "peak_at_tag_step_pm1": float(np.mean([abs(x[1] - k) <= 1 for x in v])) if v else None,
                                                "mean_pred_at_tag_step": float(np.mean([x[2] for x in v if x[2] is not None])) if v else None}
                                        for k, v in imag["tag"].items()},
            "from_near_miss_without_tag_in_horizon": {"n": len(imag["near"]), "peak_over_0.5": float(np.mean([x > 0.5 for x in imag["near"]])) if imag["near"] else None},
            "horizon": a.horizon, "actions": "recorded ego actions (open loop), prior steps from the posterior at the start",
        },
        "visible_err_by_distance_m": {k: {"n": len(v), "err_mean_m": float(np.mean(v)) if v else None} for k, v in vis_by_dist.items()},
        "multi_step_belief_err_m": {str(h): {k: float(np.mean(v)) for k, v in d.items()} | {"n": len(d["imagined"])}
                                    for h, d in multi.items()},
        "finite_horizon": {"cont_pred_q5_50_95": q(cont_all, (5, 50, 95)), "cont_pred_last_step_mean": float(np.mean(cont_last)),
                           "gamma": gamma},
        "wall_s": round(time.time() - t0, 1),
    }
    if expo["p"]:
        p_, y_ = np.array(expo["p"]), np.array(expo["y"])
        bins = np.linspace(0, 1, 11)
        k = np.clip(np.digitize(p_, bins) - 1, 0, 9)
        res["exposure_head"] = {
            "n": int(len(p_)), "rate": float(y_.mean()), "pred_mean": float(p_.mean()),
            "auc": auc(p_[y_ > 0.5], p_[y_ < 0.5]), "brier": float(np.mean((p_ - y_) ** 2)),
            "brier_base_rate": float(np.mean((y_.mean() - y_) ** 2)),
            "reliability": [{"bin": f"{bins[b]:.1f}-{bins[b + 1]:.1f}", "n": int((k == b).sum()),
                             "pred": float(p_[k == b].mean()), "rate": float(y_[k == b].mean())} for b in range(10) if (k == b).any()],
        }
    if value_rows:
        v = np.array(value_rows)
        bins = [(0, 10), (11, 50), (51, 150), (151, 10**6)]
        res["finite_horizon"]["value_vs_steps_left"] = {
            f"{lo}-{hi if hi < 10**6 else 'end'}": {"n": int(((v[:, 0] >= lo) & (v[:, 0] <= hi)).sum()),
                                                  "value_mean": float(v[(v[:, 0] >= lo) & (v[:, 0] <= hi), 1].mean()),
                                                  "realised_return_mean": float(v[(v[:, 0] >= lo) & (v[:, 0] <= hi), 2].mean())}
            for lo, hi in bins}
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")  # written then renamed: a reader never sees a partial file (review RD-18)
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(p)
    loc = res["localization"]
    print(json.dumps({"ckpt": a.ckpt, "role": prov.role,
                      "seen_then_lost_err_m": {k: loc[k]["seen_then_lost"]["err_mean_m"]["mean"] for k in loc},
                      "reward": {k: v["mean"] for k, v in res["reward_head"]["role_signed_prediction"].items()},
                      "auc_tag_vs_near": res["reward_head"]["auc_tag_vs_near_miss"],
                      "exposure_auc": res.get("exposure_head", {}).get("auc"),
                      "belief_err_15_steps_open_loop": res["multi_step_belief_err_m"]["15"],
                      "cont_last": res["finite_horizon"]["cont_pred_last_step_mean"],
                      "value": res["finite_horizon"].get("value_vs_steps_left")}))


if __name__ == "__main__":
    main()
