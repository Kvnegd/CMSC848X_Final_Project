"""Scoring opponent-position beliefs on fixed recorded histories (docs/CAMGAME.md "Belief metrics").

A belief is a probability vector over the K walkable cells at every observation step of a round. It is
scored against the opponent's true position (a hidden label) by:

* ``p_true``: probability assigned to the opponent's true cell;
* ``err_mean_m``: distance (m) from the belief's expected position to the true position;
* ``err_map_m``: distance (m) from the most probable cell's centre to the true position;
* probability quality: ``nll`` (negative log probability of the true cell, nats), ``hdr90_hit`` (true cell inside
  the smallest set of cells holding 90% of the mass; a calibrated belief scores about 0.9) and
  ``hdr90_area_m2`` (that set's area: sharpness).

Steps are grouped by the time since the opponent was last in the role's own image (``in_view``):
``visible``, then bins of steps since the last sighting, and ``never_seen`` for steps before the first
sighting of the round (a fresh spawn). Every model and baseline is scored on the same steps.

Baselines (no learning): ``uniform`` (the map prior) and ``last_seen`` (a Gaussian centred on the
opponent's true position at the last sighting, whose standard deviation grows at the opponent's top
speed, restricted to walkable cells; uniform before the first sighting). ``last_seen`` reads the true
position at sightings, so it is an optimistic tracker, not a camera-only one.
"""

from __future__ import annotations

import pathlib
from typing import Any, Iterable, Sequence

import numpy as np

from hideseek.camgame import constants as C
from hideseek.camgame.grid import cell_centers, map_image, walkable_mask

BINS: tuple[tuple[str, int, int], ...] = (
    ("visible", 0, 0), ("1-5", 1, 5), ("6-15", 6, 15), ("16-30", 16, 30), ("31-60", 31, 60), ("61+", 61, 10**9),
)


def load_round(path: str | pathlib.Path) -> dict[str, np.ndarray]:
    """Load one recorded round (``scripts/camgame/record_chases.py`` format)."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load_split(root: str | pathlib.Path, split: str, limit: int | None = None) -> list[dict[str, np.ndarray]]:
    """All rounds of a split, in seed order."""
    files = sorted(pathlib.Path(root, split).glob("round_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    return [load_round(p) for p in files[:limit]]


def since_seen(in_view: np.ndarray) -> np.ndarray:
    """Steps since the opponent was last in view (0 = in view now, -1 = never seen yet this round)."""
    out = np.full(len(in_view), -1, dtype=np.int64)
    last = None
    for t, v in enumerate(in_view):
        if v:
            last = t
        out[t] = -1 if last is None else t - last
    return out


def true_positions(rec: dict[str, np.ndarray], role: int) -> np.ndarray:
    """``float64[T+1, 2]`` opponent centre (m) at each observation."""
    return rec["pose"][:, 1 - role, :2].astype(np.float64)


def rec_layout(rec: dict[str, np.ndarray], default: str = C.LAYOUT) -> str:
    """The map a recorded round was played on."""
    return str(np.asarray(rec["layout"]).item()) if "layout" in rec else default


def score(probs: np.ndarray, rec: dict[str, np.ndarray], role: int, layout: str | None = None) -> dict[str, np.ndarray]:
    """Per-step scores of a belief sequence ``probs`` [T+1, K_CELLS] (canvas) for ``role`` in a recorded round."""
    centers = cell_centers()
    tp = true_positions(rec, role)
    label = rec["opp_cell"][:, role].astype(np.int64)
    p = probs / probs.sum(-1, keepdims=True)
    exp_pos = p @ centers
    map_pos = centers[p.argmax(-1)]
    p_true = p[np.arange(len(p)), label]
    # 90% highest-probability region: the smallest set of cells holding >= 90% of the mass
    order = np.argsort(-p, axis=-1)
    sorted_p = np.take_along_axis(p, order, -1)
    k90 = (np.cumsum(sorted_p, -1) < 0.9).sum(-1) + 1  # cells in the region
    tol = 1e-12
    above = (p > p_true[:, None] + tol).sum(-1)  # cells strictly more probable than the true one
    ties = (np.abs(p - p_true[:, None]) <= tol).sum(-1)  # cells as probable (the true one included)
    return {
        "p_true": p_true,
        "nll": -np.log(np.clip(p_true, 1e-12, None)),  # log score of the true cell (nats; uniform ~ log K)
        # true cell inside the 90% region (calibrated: ~0.9); within a tie at the boundary, the expected share
        "hdr90_hit": np.clip((k90 - above) / ties, 0.0, 1.0),
        "hdr90_area_m2": k90 * C.GRID_CELL ** 2,
        "err_mean_m": np.linalg.norm(exp_pos - tp, axis=-1),
        "err_map_m": np.linalg.norm(map_pos - tp, axis=-1),
        "since": since_seen(rec["in_view"][:, role]),
    }


def summarize(per_round: Sequence[dict[str, np.ndarray]], n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Pool per-step scores over rounds, by bin, with a round-level bootstrap 95% CI of each mean."""
    rng = np.random.default_rng(seed)
    groups = [("never_seen", lambda s: s < 0), ("seen_then_lost", lambda s: s > 0)] + \
             [(name, (lambda lo, hi: (lambda s: (s >= lo) & (s <= hi)))(lo, hi)) for name, lo, hi in BINS]
    out: dict[str, Any] = {}
    for name, sel in groups:
        rows = {}
        for metric in ("p_true", "nll", "hdr90_hit", "hdr90_area_m2", "err_mean_m", "err_map_m"):
            sums = np.array([r[metric][sel(r["since"])].sum() for r in per_round])
            cnts = np.array([sel(r["since"]).sum() for r in per_round])
            n = int(cnts.sum())
            if n == 0:
                rows[metric] = None
                continue
            mean = float(sums.sum() / n)
            boots = []
            for _ in range(n_boot):
                idx = rng.integers(len(per_round), size=len(per_round))
                c = cnts[idx].sum()
                if c > 0:
                    boots.append(sums[idx].sum() / c)
            lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
            rows[metric] = {"mean": mean, "ci95": [float(lo), float(hi)]}
        rows["steps"] = int(sum(sel(r["since"]).sum() for r in per_round))
        out[name] = rows
    return out


# ---------------------------------------------------------------------------------------------- baselines
def uniform_beliefs(rec: dict[str, np.ndarray], layout: str | None = None) -> np.ndarray:
    m = walkable_mask(layout or rec_layout(rec)).astype(np.float64)
    return np.broadcast_to(m / m.sum(), (len(rec["tag"]), m.size)).copy()


def last_seen_beliefs(rec: dict[str, np.ndarray], role: int, sigma0: float = 0.5,
                      speed: float | None = None, layout: str | None = None) -> np.ndarray:
    """Gaussian around the last sighting (true position), sigma = sigma0 + speed * time since sighting."""
    m = walkable_mask(layout or rec_layout(rec))
    centers = cell_centers()
    speed = C.SPEED[1 - role] if speed is None else speed
    tp = true_positions(rec, role)
    since = since_seen(rec["in_view"][:, role])
    T1 = len(since)
    out = np.broadcast_to(m / m.sum(), (T1, m.size)).astype(np.float64)
    last = None
    for t in range(T1):
        if since[t] == 0:
            last = tp[t]
        if last is None:
            continue
        sigma = sigma0 + speed * C.DT * since[t]
        d2 = ((centers - last) ** 2).sum(-1)
        w = np.exp(-0.5 * d2 / (sigma * sigma)) * m
        out[t] = w / w.sum() if w.sum() > 0 else m / m.sum()
    return out


def camera_last_seen_beliefs(rec: dict[str, np.ndarray], role: int, sigma0: float = 0.5,
                             speed: float | None = None, layout: str | None = None) -> np.ndarray:
    """Camera-only tracker: a Gaussian around the opponent position estimated from the role's OWN image
    (colour detection, ``detect.py``) at the last frame where it was detected, widening at the opponent's top
    speed; uniform before the first detection. Uses only public data (own image, own pose). The detector is
    written for the cylinder renderer, so it is only meaningful on rounds recorded with it."""
    from hideseek.camgame.detect import detect_opponent

    m = walkable_mask(layout or rec_layout(rec))
    centers = cell_centers()
    speed = C.SPEED[1 - role] if speed is None else speed
    T1 = len(rec["tag"])
    out = np.broadcast_to(m / m.sum(), (T1, m.size)).astype(np.float64)
    last, last_t = None, None
    for t in range(T1):
        x, y, th = (float(v) for v in rec["pose"][t, role, :3])
        est = detect_opponent(rec["image"][t, role], role, (x, y, th))
        if est is not None:
            last, last_t = np.array(est), t
        if last is None:
            continue
        sigma = sigma0 + speed * C.DT * (t - last_t)
        w = np.exp(-0.5 * ((centers - last) ** 2).sum(-1) / (sigma * sigma)) * m
        out[t] = w / w.sum() if w.sum() > 0 else m / m.sum()
    return out


def model_beliefs(agent: Any, recs: Iterable[dict[str, np.ndarray]], role: int, seed: int = 0, chunk: int = 8) -> list[np.ndarray]:
    """Posterior beliefs of a :class:`dreamer.camgame_agent.CamAgent` filtered over whole recorded rounds,
    using only the role's public observations and its own past actions."""
    import torch

    recs = list(recs)
    out: list[np.ndarray] = []
    wm = agent._wm
    for i in range(0, len(recs), chunk):
        part = recs[i:i + chunk]
        a = np.stack([r["action"][:, role] for r in part]).astype(np.int64)
        onehot = np.zeros(a.shape + (C.NUM_ACTIONS,), np.float32)
        valid = a >= 0
        valid[:, 0] = False
        onehot[valid, a[valid]] = 1.0
        n, T1 = a.shape
        is_first = np.zeros((n, T1), np.float32)
        is_first[:, 0] = 1.0
        lays = [rec_layout(r) for r in part]
        batch = {
            "image": np.stack([r["image"][:, role] for r in part]),
            "map": np.stack([np.broadcast_to(map_image(l), (T1,) + map_image(l).shape) for l in lays]),
            "pose": np.stack([r["obs_pose"][:, role] for r in part]),
            "clock": np.stack([r["clock"] for r in part]),
            "action": onehot, "is_first": is_first, "is_terminal": np.zeros((n, T1), np.float32),
        }
        torch.manual_seed(seed + i)
        with torch.no_grad():
            data = wm.preprocess(batch)
            embed = wm.encoder(data)
            post, _ = wm.dynamics.observe(embed, data["action"], data["is_first"])
            mask = torch.as_tensor(np.stack([walkable_mask(l) for l in lays]).astype(np.float32)[:, None, :], device=data["image"].device)
            feat = wm.dynamics.get_feat(post)
            if getattr(wm, "belief_kind", "head") == "filter":  # recurrent filtered belief (dreamer/camgame_filter.py)
                pose_obs = np.stack([r["obs_pose"][:, role] for r in part])
                probs = wm.filter_sequence(feat, data["is_first"], lays, pose_obs)[0].cpu().numpy()
            else:
                probs = torch.softmax(wm.belief_logits(feat, mask), -1).cpu().numpy()
        out.extend(list(probs))
    return out


def evaluate_all(recs: Sequence[dict[str, np.ndarray]], role: int, agent: Any = None, seed: int = 0,
                 layout: str | None = None) -> dict[str, Any]:
    """Score the model (if given) and both baselines on identical histories (each round on its own map)."""
    res: dict[str, Any] = {"rounds": len(recs), "role": C.ROLE_NAMES[role],
                           "layouts": sorted({rec_layout(r) for r in recs})}
    res["uniform"] = summarize([score(uniform_beliefs(r), r, role) for r in recs])
    res["last_seen"] = summarize([score(last_seen_beliefs(r, role), r, role) for r in recs])
    if agent is not None:
        probs = model_beliefs(agent, recs, role, seed=seed)
        res["model"] = summarize([score(p, r, role) for p, r in zip(probs, recs)])
    return res
