"""Camera-game Dreamer agent (docs/CAMGAME.md step 3): NM512 RSSM + imagination actor-critic, plus a
categorical opponent-position belief that the actor can read.

* :class:`BeliefWorldModel` subclasses NM512's ``WorldModel``. A small CNN encodes the ego camera
  image; an MLP encodes the approved self-pose and the public clock; the RSSM conditions on the
  previous ego action. :class:`BeliefHead` decodes, from the latent ``[h, z]``, a categorical
  distribution over the walkable cells of the known floor plan, trained with cross-entropy against the
  opponent's true cell read from replay (``priv_opp_cell``; training only).
* :class:`BeliefActor` replaces NM512's actor. It reads the latent and a small CNN encoding of a grid:
  the predicted belief (``actor_input: belief``) or an uninformative uniform map prior of the same
  shape (``actor_input: prior``, the matched control). The grid is computed from the latent in every
  setting where the actor runs: environment steps, imagination and evaluation. No gradient flows from
  the actor into the belief head or the world model.
* Nothing in the policy path reads a ``priv_`` key: the encoder selects keys by an explicit allow-list
  (``^(image|map)$`` for the CNN: the camera image with the static floor plan as a 4th channel;
  ``^(pose|clock)$`` for the MLP) and NM512 patch 6 asserts that no ``priv_`` key is selected.

Vendored NM512 files are not modified; everything here subclasses them.
"""

from __future__ import annotations

import copy
import pathlib
import sys
from typing import Any, Iterable, Optional

import numpy as np
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
NM512_DIR = ROOT / "dreamer" / "nm512"
for _p in (str(ROOT), str(NM512_DIR)):
    if _p not in sys.path:
        sys.path.append(_p)

import models  # noqa: E402  (NM512)
import networks  # noqa: E402
import tools  # noqa: E402

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.grid import K_CELLS, N_CELLS  # noqa: E402


# ---------------------------------------------------------------------------------------------- config
def load_config(names: Iterable[str] = ("camgame",), **overrides: Any):
    """NM512 ``defaults`` + the named blocks of NM512 ``configs.yaml`` / ``configs/camgame.yaml`` + overrides."""
    import argparse

    import ruamel.yaml as yaml

    configs = yaml.safe_load((NM512_DIR / "configs.yaml").read_text())
    configs.update(yaml.safe_load((ROOT / "configs" / "camgame.yaml").read_text()))

    def update(base: dict, new: dict) -> None:
        for k, v in new.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                update(base[k], v)
            else:
                base[k] = v

    merged: dict = {}
    for name in ["defaults", *names]:
        update(merged, copy.deepcopy(configs[name]))
    update(merged, overrides)
    return argparse.Namespace(**{k: tools.args_type(v)(v) for k, v in merged.items()})


def obs_space(image_size: int = C.IMAGE_SIZE):
    """gym Dict space of the public observation keys (what the encoder may read)."""
    import gym

    return gym.spaces.Dict({
        "image": gym.spaces.Box(0, 255, (image_size, image_size, 3), dtype=np.uint8),
        "map": gym.spaces.Box(0, 255, (image_size, image_size, 1), dtype=np.uint8),  # the floor plan (canvas)
        "pose": gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32),
        "clock": gym.spaces.Box(0.0, 1.0, (2,), dtype=np.float32),
    })


def act_space():
    import gym

    return gym.spaces.Discrete(C.NUM_ACTIONS)


# ---------------------------------------------------------------------------------------------- heads
class BeliefHead(nn.Module):
    """Latent ``[h, z]`` -> logits over the canvas cells (48 x 48); the map's walkable mask is applied outside."""

    def __init__(self, feat_size: int, n_cells: int, hidden: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_size, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, n_cells),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


class ExposureHead(nn.Module):
    """Latent ``[h, z]`` -> logit that the opponent's camera shows this agent (``priv_exposed``; training target only).
    It feeds the Hider's imagined exposure penalty; no actor or critic reads it."""

    def __init__(self, feat_size: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_size, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)[..., 0]


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Remove cells where no body can stand on this map (mask 0) from a categorical over canvas cells."""
    return logits.float() + (mask.float() - 1.0) * 1e9


class GridEncoder(nn.Module):
    """Small CNN reading a canvas probability vector as a 48 x 48 image of the floor plan."""

    def __init__(self, n: int = N_CELLS, out: int = 256) -> None:
        super().__init__()
        self.n = n
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.SiLU(),  # 48 -> 24
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),  # -> 12
        )
        side = (n + 3) // 4
        self.fc = nn.Sequential(nn.Linear(32 * side * side, out), nn.LayerNorm(out), nn.SiLU())

    def forward(self, p: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """``p`` [..., n*n] probabilities; ``scale`` [..., 1] = walkable cells on the map (uniform -> 1.0)."""
        lead = p.shape[:-1]
        img = (p * scale).reshape(-1, 1, self.n, self.n)
        h = self.conv(img)
        return self.fc(h.reshape(h.shape[0], -1)).reshape(*lead, -1)


class BeliefActor(nn.Module):
    """Actor over ``[feat, GridEncoder(grid)]``; the grid is the predicted belief or the map's uniform prior.

    ``self.mask`` (float [..., K]) holds the walkable mask of the current map(s); callers set it before acting
    or training (it broadcasts over imagination steps)."""

    def __init__(self, config, feat_size: int, belief_head: BeliefHead, input_mode: str) -> None:
        super().__init__()
        assert input_mode in ("belief", "prior"), input_mode
        self.input_mode = input_mode
        self._belief_head = (belief_head,)  # a reference, NOT a submodule: the actor never trains it
        self.mask: Optional[torch.Tensor] = None
        # Filtered belief (belief_kind 'filter'): the belief is recurrent state, so callers set the grid the actor
        # reads for the features they pass (same leading shape); None for the stateless belief head.
        self.grid_override: Optional[torch.Tensor] = None
        self.grid = GridEncoder(N_CELLS, config.grid_embed)
        self.mlp = networks.MLP(
            feat_size + config.grid_embed, (config.num_actions,), config.actor["layers"], config.units,
            config.act, config.norm, config.actor["dist"], config.actor["std"], config.actor["min_std"],
            config.actor["max_std"], absmax=1.0, temp=config.actor["temp"], unimix_ratio=config.actor["unimix_ratio"],
            outscale=config.actor["outscale"], device=config.device, name="Actor",
        )

    def grid_input(self, feat: torch.Tensor) -> torch.Tensor:
        """The probability grid this actor reads at latent ``feat`` (no gradient)."""
        assert self.mask is not None, "set BeliefActor.mask to the map's walkable mask first"
        with torch.no_grad():
            if self.input_mode == "belief" and self.grid_override is not None:
                g = self.grid_override
                assert g.shape[:-1] == feat.shape[:-1], (g.shape, feat.shape)
                return g.detach()
            if self.input_mode == "belief":
                assert not isinstance(self._belief_head[0], _filter_cls()), "filtered belief: set actor.grid_override"
                return torch.softmax(masked_logits(self._belief_head[0](feat.detach()), self.mask), -1)
            m = self.mask.float()
            return (m / m.sum(-1, keepdim=True)).expand(*feat.shape[:-1], -1)

    def forward(self, feat: torch.Tensor):
        p = self.grid_input(feat)
        scale = self.mask.float().sum(-1, keepdim=True).expand(*p.shape[:-1], 1)
        g = self.grid(p.to(feat.dtype), scale.to(feat.dtype))
        return self.mlp(torch.cat([feat, g], -1))


def _filter_cls():
    from dreamer.camgame_filter import FilterBelief

    return FilterBelief


# ---------------------------------------------------------------------------------------------- losses
def belief_mask(is_first: torch.Tensor, clock: torch.Tensor, burnin: int) -> torch.Tensor:
    """[B, T] weights: 0 for the first ``burnin`` steps of a chunk that starts mid-round (its latent
    starts without memory); chunks that start at a real round start (clock = 1) count from step 0."""
    B, T = is_first.shape
    steps = torch.arange(T, device=is_first.device)[None, :].expand(B, T)
    true_start = (clock[:, :1, 0] >= 1.0 - 1e-6).expand(B, T)
    return ((steps >= burnin) | true_start).float()


def belief_loss(logits: torch.Tensor, cell: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Cross-entropy of the (map-masked) cell logits against the opponent's true cell, weighted by ``mask`` [B, T]."""
    logp = torch.log_softmax(logits.float(), -1)
    tgt = cell.long().unsqueeze(-1)
    nll = -logp.gather(-1, tgt).squeeze(-1)
    w = mask
    loss = (nll * w).sum() / w.sum().clamp(min=1.0)
    with torch.no_grad():
        p_true = (logp.gather(-1, tgt).squeeze(-1).exp() * w).sum() / w.sum().clamp(min=1.0)
        acc = ((logp.argmax(-1) == cell.long()).float() * w).sum() / w.sum().clamp(min=1.0)
    return loss, {"belief_ce": float(loss.detach()), "belief_p_true": float(p_true), "belief_acc": float(acc)}


def coverage_bonus(xy_m: torch.Tensor, visited0: torch.Tensor, scale: float, cap_cells: int,
                   cell_m: float = 2.0, canvas_half: float = C.CANVAS_HALF) -> torch.Tensor:
    """First-visit coverage bonus along imagined trajectories.

    ``xy_m`` [H, N, 2]: own positions (m) of the imagined states (index 0 = the start state); ``visited0`` [N, C]:
    the cells the agent has occupied this round up to and including the start (C = side x side cells of ``cell_m``
    on the canvas). Reward for arriving at state h: ``scale`` if its cell is not yet visited (counting imagined
    states before it) and fewer than ``cap_cells`` cells have been credited this round, else 0. Cells credited
    before the start are those visited after the round's first position: ``visited0.sum() - 1``.
    Returns [H, N] (row 0 is 0: the start cell is already visited)."""
    side = int(round(2 * canvas_half / cell_m))
    ij = torch.clamp(torch.floor((xy_m + canvas_half) / cell_m).long(), 0, side - 1)
    cells = ij[..., 1] * side + ij[..., 0]  # [H, N]
    visited = visited0.bool().clone()
    credited = (visited.sum(-1) - 1).clamp(min=0)
    out = torch.zeros(cells.shape, dtype=xy_m.dtype, device=xy_m.device)
    rows = torch.arange(cells.shape[1], device=cells.device)
    for h in range(1, cells.shape[0]):
        c = cells[h]
        new = (~visited[rows, c]) & (credited < cap_cells)
        out[h] = scale * new.to(out.dtype)
        visited[rows, c] = True
        credited = credited + new.long()
    return out


def load_world_model(agent: "CamAgent", path, allow_new: tuple = ("heads.exposure.",)) -> list[str]:
    """Load the world model (``_wm.*``) of a checkpoint into ``agent``. Heads the checkpoint lacks may only be ones in
    ``allow_new`` (they keep their fresh initialisation and must be fit before use); anything else missing or
    unexpected raises. Returns the new heads' parameter names."""
    ck = torch.load(path, map_location=agent._config.device)
    wm_state = {k[len("_wm."):]: v for k, v in ck["agent_state_dict"].items() if k.startswith("_wm.")}
    res = agent._wm.load_state_dict(wm_state, strict=False)
    bad = [k for k in res.missing_keys if not k.startswith(allow_new)] + list(res.unexpected_keys)
    if bad:
        raise RuntimeError(f"{path}: world-model keys do not match: {bad[:5]}")
    return list(res.missing_keys)


# ---------------------------------------------------------------------------------------------- models
class BeliefWorldModel(models.WorldModel):
    """NM512 world model + :class:`BeliefHead` (cross-entropy on ``priv_opp_cell`` from replay)."""

    def __init__(self, obs_space, act_space, step, config) -> None:
        config.aux_mode = "off"
        super().__init__(obs_space, act_space, step, config)
        self.feat_size = (config.dyn_stoch * config.dyn_discrete + config.dyn_deter) if config.dyn_discrete \
            else (config.dyn_stoch + config.dyn_deter)
        self.belief_kind = getattr(config, "belief_kind", "head")
        if self.belief_kind == "filter":
            from dreamer.camgame_filter import FilterBelief

            role = getattr(config, "role", None)
            assert role in C.ROLE_NAMES, "belief_kind 'filter' needs config.role ('seeker' or 'hider')"
            self.role_index = C.ROLE_NAMES.index(role)
            self.heads["belief"] = FilterBelief(
                self.feat_size, self.role_index, int(config.filter_channels), int(config.filter_bearing),
                int(config.filter_substeps), float(config.filter_eps), float(config.filter_eta),
                getattr(config, "belief_hidden", 512)).to(config.device)
        else:
            self.heads["belief"] = BeliefHead(self.feat_size, K_CELLS, getattr(config, "belief_hidden", 512)).to(config.device)
        self._geo_input = None  # (layouts [B], own pose obs [B, T, 4]) of the batch being trained (filter only)
        self.last_beliefs: Optional[torch.Tensor] = None  # [B, T, K] filtered beliefs of the last batch (detached)
        if getattr(config, "exposure_head", False):
            self.heads["exposure"] = ExposureHead(self.feat_size).to(config.device)
        # Rebuild the optimizer so it includes the belief head (NM512 collects parameters at init).
        self._model_opt = tools.Optimizer(
            "model", self.parameters(), config.model_lr, config.opt_eps, config.grad_clip, config.weight_decay,
            opt=config.opt, use_amp=self._use_amp,
        )

    def preprocess(self, obs):
        """NM512 preprocessing, plus the floor-plan channel scaled to [0, 1] like the camera image."""
        obs = super().preprocess(obs)
        if "map" in obs:
            obs["map"] = obs["map"] / 255.0
        return obs

    def filter_sequence(self, feat: torch.Tensor, is_first: torch.Tensor, layouts, pose_obs: np.ndarray,
                        b0: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Run the filtered belief over sequences: ``feat`` [B, T, F], ``is_first`` [B, T], ``layouts`` [B] map names,
        ``pose_obs`` [B, T, 4] own pose observations (public). Returns beliefs [B, T, K], detector logits
        [B, T, n_bins + 1] and the per-step geometry (flattened over B * T)."""
        from dreamer.camgame_filter import geometry

        fb = self.heads["belief"]
        B, T = feat.shape[:2]
        names = np.repeat(np.asarray([str(l) for l in layouts]), T)
        geo = geometry(names, np.asarray(pose_obs, np.float64).reshape(B * T, -1), self.role_index, fb.n_bearing, feat.device)
        walk = geo["walk"].reshape(B, T, -1)[:, 0]
        valid = geo["valid"].reshape(B, T, 9, -1)[:, 0]
        vis, bins = geo["vis"].reshape(B, T, -1), geo["bins"].reshape(B, T, -1)
        b = fb.uniform(walk) if b0 is None else b0
        g_all = fb.film(feat)  # [B, T, 4C]: does not depend on the belief, so computed for all steps at once
        det_all = fb.detect(feat)
        outs, dets = [], []
        for t in range(T):
            b, det = fb.step(b, feat[:, t], walk, valid, vis[:, t], bins[:, t], is_first[:, t], g=g_all[:, t], det=det_all[:, t])
            outs.append(b)
            dets.append(det)
        return torch.stack(outs, 1), torch.stack(dets, 1), geo

    def belief_logits(self, feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Logits over canvas cells with the map's non-walkable cells removed."""
        return masked_logits(self.heads["belief"](feat), mask)

    def _train(self, data):
        """NM512 ``WorldModel._train`` plus the belief cross-entropy (same optimizer step)."""
        data = self.preprocess(data)
        cfg = self._config
        with tools.RequiresGrad(self):
            with torch.cuda.amp.autocast(self._use_amp):
                embed = self.encoder(data)
                post, prior = self.dynamics.observe(embed, data["action"], data["is_first"])
                kl_loss, kl_value, dyn_loss, rep_loss = self.dynamics.kl_loss(
                    post, prior, cfg.kl_free, cfg.dyn_scale, cfg.rep_scale)
                feat = self.dynamics.get_feat(post)
                preds = {}
                for name, head in self.heads.items():
                    if name in ("belief", "exposure"):
                        continue
                    pred = head(feat if name in cfg.grad_heads else feat.detach())
                    preds.update(pred) if isinstance(pred, dict) else preds.__setitem__(name, pred)
                losses = {name: -pred.log_prob(data[name]) for name, pred in preds.items()}
                model_loss = sum(v * self._scales.get(k, 1.0) for k, v in losses.items()) + kl_loss
                total = torch.mean(model_loss)
                bmets = {}
                if "priv_opp_cell" in data and self.belief_kind == "filter":
                    from dreamer.camgame_filter import detector_target

                    layouts, pose_obs = self._geo_input
                    bf, det, geo = self.filter_sequence(feat if cfg.belief_grad else feat.detach(), data["is_first"], layouts, pose_obs)
                    mask = belief_mask(data["is_first"], data["clock"], cfg.belief_burnin)
                    bl, bmets = belief_loss(torch.log(bf.clamp(min=1e-12)), data["priv_opp_cell"], mask)
                    fb = self.heads["belief"]
                    tgt = detector_target(geo, data["priv_opp_cell"].reshape(-1), data["priv_in_view"].reshape(-1), fb.n_bins)
                    dl = torch.nn.functional.cross_entropy(det.reshape(-1, det.shape[-1]), tgt)
                    total = total + cfg.belief_scale * bl + float(cfg.filter_det_scale) * dl
                    with torch.no_grad():
                        bmets.update({"detector_ce": float(dl), "detector_acc": float((det.reshape(-1, det.shape[-1]).argmax(-1) == tgt).float().mean()),
                                      "detector_in_view_rate": float((tgt < fb.n_bins).float().mean())})
                    self.last_beliefs = bf.detach()
                elif "priv_opp_cell" in data:
                    logits = masked_logits(self.heads["belief"](feat if cfg.belief_grad else feat.detach()), data["belief_mask"])
                    mask = belief_mask(data["is_first"], data["clock"], cfg.belief_burnin)
                    bl, bmets = belief_loss(logits, data["priv_opp_cell"], mask)
                    total = total + cfg.belief_scale * bl
                if "exposure" in self.heads and "priv_exposed" in data:
                    # Is this agent in the opponent's camera view? Trained on the latent it is used with (gradient
                    # into the latent, like the reward head), with the belief's burn-in mask (a memoryless latent
                    # cannot know where the opponent looks).
                    xl = self.heads["exposure"](feat).float()
                    tgt = data["priv_exposed"].float()
                    w = belief_mask(data["is_first"], data["clock"], cfg.belief_burnin)
                    el = torch.nn.functional.binary_cross_entropy_with_logits(xl, tgt, reduction="none")
                    el = (el * w).sum() / w.sum().clamp(min=1.0)
                    total = total + float(getattr(cfg, "exposure_scale", 1.0)) * el
                    with torch.no_grad():
                        pe = torch.sigmoid(xl)
                        bmets.update({"exposure_loss": float(el), "exposure_pred_mean": float((pe * w).sum() / w.sum().clamp(min=1.0)),
                                      "exposure_rate": float((tgt * w).sum() / w.sum().clamp(min=1.0))})
            metrics = self._model_opt(total, self.parameters())
        metrics.update({f"{k}_loss": float(torch.mean(v).detach()) for k, v in losses.items()})
        metrics.update(bmets)
        metrics["kl"] = float(torch.mean(kl_value).detach())
        metrics["dyn_loss"] = float(torch.mean(dyn_loss).detach())
        metrics["rep_loss"] = float(torch.mean(rep_loss).detach())
        post = {k: v.detach() for k, v in post.items()}
        return post, {"feat": feat.detach()}, metrics


class BeliefImagBehavior(models.ImagBehavior):
    """NM512 imagination actor-critic whose actor is a :class:`BeliefActor`."""

    def __init__(self, config, world_model: BeliefWorldModel) -> None:
        super().__init__(config, world_model)
        self.actor = BeliefActor(config, world_model.feat_size, world_model.heads["belief"], config.actor_input).to(config.device)
        kw = dict(wd=config.weight_decay, opt=config.opt, use_amp=self._use_amp)
        self._actor_opt = tools.Optimizer("actor", self.actor.parameters(), config.actor["lr"], config.actor["eps"],
                                          config.actor["grad_clip"], **kw)
        # Steps left in the scored round at each imagination start (float [N]), set by CamAgent.train_step when
        # ``finite_horizon`` is on; None keeps NM512's infinite-horizon targets.
        self.steps_left: Optional[torch.Tensor] = None
        # Filtered belief: per-start context for imagination (set by CamAgent.train_step), else None.
        self.filter_ctx: Optional[dict] = None

    def _imagine(self, start, policy, horizon):
        """NM512 ``_imagine``; with a filtered belief, the belief is carried along each imagined trajectory: own pose
        stepped by the game's movement rules (``kinematics.step_pose``; the Seeker freezes after a predicted tag),
        the cells it can see from the floor plan, and the detector on the imagined latent. The actor reads the
        belief of each imagined state (``actor.grid_override``, left set to the whole [H, N, K] sequence for the
        actor-loss pass)."""
        ctx = self.filter_ctx
        if ctx is None:
            return super()._imagine(start, policy, horizon)
        from dreamer.camgame_filter import geometry_xyth
        from hideseek.camgame.kinematics import step_pose

        wm = self._world_model
        dyn, fb = wm.dynamics, wm.heads["belief"]
        flatten = lambda x: x.reshape([-1] + list(x.shape[2:]))
        state = {k: flatten(v) for k, v in start.items()}
        b = ctx["b0"]
        x, y, th, frz = (np.array(ctx[k]) for k in ("x", "y", "th", "frz"))
        feats, actions, states, grids = [], [], [], []
        for _ in range(horizon):
            feat = dyn.get_feat(state)
            self.actor.grid_override = b
            action = policy(feat.detach()).sample()
            succ = dyn.img_step(state, action)
            feats.append(feat); actions.append(action); states.append(state); grids.append(b)
            with torch.no_grad():
                x, y, th, frz = step_pose(x, y, th, frz, action.argmax(-1).cpu().numpy(), ctx["walls"], C.SPEED[fb.role])
                nfeat = dyn.get_feat(succ)
                if fb.role == C.SEEKER:
                    tag = (wm.heads["reward"](nfeat).mode()[..., 0] > 0.5).cpu().numpy()
                    frz = np.where(tag, C.FREEZE_STEPS, frz)
                geo = geometry_xyth(ctx["names"], x, y, th, fb.role, fb.n_bearing, feat.device)
                b, _ = fb.step(b, nfeat, ctx["walk"], ctx["valid"], geo["vis"], geo["bins"])
            state = succ
        self.actor.grid_override = torch.stack(grids)
        return torch.stack(feats), {k: torch.stack([st[k] for st in states]) for k in states[0]}, torch.stack(actions)

    def _train(self, start, objective):
        """NM512 ``ImagBehavior._train`` (same computation), plus, with ``actor_terminal_mask`` and ``steps_left`` set,
        no actor loss and no entropy bonus for actions taken at or after the end of the round (imagined state
        ``h >= steps_left``): the reward for arriving at the final state and the critic's targets are unchanged
        (docs/CAMGAME_AUDIT.md 11, review finding RD-08)."""
        mask_on = bool(getattr(self._config, "actor_terminal_mask", False)) and self.steps_left is not None
        if not mask_on:
            return super()._train(start, objective)
        self._update_slow_target()
        metrics = {}
        with tools.RequiresGrad(self.actor):
            with torch.cuda.amp.autocast(self._use_amp):
                imag_feat, imag_state, imag_action = self._imagine(start, self.actor, self._config.imag_horizon)
                reward = objective(imag_feat, imag_state, imag_action)
                actor_ent = self.actor(imag_feat).entropy()
                target, weights, base = self._compute_target(imag_feat, imag_state, reward)
                actor_loss, mets = self._compute_actor_loss(imag_feat, imag_action, target, weights, base)
                H = actor_loss.shape[0]
                h = torch.arange(H, device=actor_loss.device, dtype=actor_loss.dtype)[:, None, None]
                legal = (h < self.steps_left.to(actor_loss.dtype)[None, :, None]).to(actor_loss.dtype)  # [H, N, 1]
                actor_loss = actor_loss * legal
                actor_loss -= self._config.actor["entropy"] * actor_ent[:-1, ..., None] * legal
                actor_loss = torch.mean(actor_loss)
                metrics.update(mets)
                metrics["actor_legal_share"] = float(legal.mean())
                value_input = imag_feat
        with tools.RequiresGrad(self.value):
            with torch.cuda.amp.autocast(self._use_amp):
                value = self.value(value_input[:-1].detach())
                target = torch.stack(target, dim=1)
                value_loss = -value.log_prob(target.detach())
                slow_target = self._slow_value(value_input[:-1].detach())
                if self._config.critic["slow_target"]:
                    value_loss -= value.log_prob(slow_target.mode().detach())
                value_loss = torch.mean(weights[:-1] * value_loss[:, :, None])
        metrics.update(tools.tensorstats(value.mode(), "value"))
        metrics.update(tools.tensorstats(target, "target"))
        metrics.update(tools.tensorstats(reward, "imag_reward"))
        metrics.update(tools.tensorstats(torch.argmax(imag_action, dim=-1).float(), "imag_action"))
        metrics["actor_entropy"] = float(torch.mean(actor_ent).detach())
        with tools.RequiresGrad(self):
            metrics.update(self._actor_opt(actor_loss, self.actor.parameters()))
            metrics.update(self._value_opt(value_loss, self.value.parameters()))
        return imag_feat, imag_state, imag_action, weights, metrics

    def _compute_target(self, imag_feat, imag_state, reward):
        """NM512's lambda-return targets, cut at the end of the scored round when ``steps_left`` is set.

        Imagined state ``h`` (0 = the start) lies ``h`` steps after the start. The round ends at
        ``h = steps_left``: the reward for arriving there still counts, nothing after it does, and the value
        does not bootstrap past it. (NM512 adds the reward of step ``h+1`` before any discount, so the
        rewards past the end are masked as well as the continuation.)"""
        inp = self._world_model.dynamics.get_feat(imag_state)
        discount = self._config.discount * self._world_model.heads["cont"](inp).mean
        if self.steps_left is not None:
            h = torch.arange(discount.shape[0], device=discount.device, dtype=discount.dtype)[:, None, None]
            left = self.steps_left.to(discount.dtype)[None, :, None]
            discount = discount * (h < left).to(discount.dtype)
            reward = reward * (h <= left).to(reward.dtype)
        value = self.value(imag_feat).mode()
        target = tools.lambda_return(reward[1:], value[:-1], discount[1:], bootstrap=value[-1],
                                     lambda_=self._config.discount_lambda, axis=0)
        weights = torch.cumprod(torch.cat([torch.ones_like(discount[:1]), discount[:-1]], 0), 0).detach()
        return target, weights, value[:-1]


class CamAgent(nn.Module):
    """One role's learner: world model + belief + imagination actor-critic (no NM512 ``Dreamer`` loop)."""

    def __init__(self, config) -> None:
        super().__init__()
        self._config = config
        self._wm = BeliefWorldModel(obs_space(), act_space(), 0, config)
        self._task_behavior = BeliefImagBehavior(config, self._wm)
        self.updates = 0
        # NM512 builds some layers on the CPU and moves the whole agent afterwards (Dreamer.to(device)).
        # Module.to() moves parameters in place, so the optimizers built above stay valid.
        self.to(config.device)

    # -------------------------------------------------------------------------- acting
    @torch.no_grad()
    def policy(self, obs: dict[str, np.ndarray], state: Optional[tuple], training: bool
               ) -> tuple[np.ndarray, tuple, np.ndarray]:
        """Actions for a batch of public observations.

        Args:
            obs: ``image`` uint8[B, H, W, 3], ``map`` uint8[B, H, W, 1], ``pose`` [B, 4], ``clock`` [B, 2],
                ``belief_mask`` [B, K] (the map's walkable cells), ``is_first`` [B], ``is_terminal`` [B]. Any other
                key is dropped before the model sees it.
            state: ``(latent, prev_action)`` from the previous call, or None.
            training: sample actions (True) or take the mode (False).

        Returns:
            ``(actions int64[B], new_state, belief float32[B, K])``: the belief is the head's prediction
            from the posterior latent (what a ``belief`` actor reads), for logging and clips.
        """
        public = {k: obs[k] for k in ("image", "map", "pose", "clock", "is_first", "is_terminal")}
        filt = self._wm.belief_kind == "filter"
        latent, action = (None, None) if state is None else state[:2]
        b_prev = None if state is None or len(state) < 3 else state[2]
        data = self._wm.preprocess(public)
        mask = torch.as_tensor(np.asarray(obs["belief_mask"], np.float32), device=self._config.device)
        self._task_behavior.actor.mask = mask
        embed = self._wm.encoder(data)
        latent, _ = self._wm.dynamics.obs_step(latent, action, embed, data["is_first"])
        feat = self._wm.dynamics.get_feat(latent)
        if filt:
            from dreamer.camgame_filter import geometry

            assert "layout" in obs, "the filtered belief needs obs['layout'] (map names; public)"
            fb = self._wm.heads["belief"]
            geo = geometry(obs["layout"], np.asarray(obs["pose"]), fb.role, fb.n_bearing, feat.device)
            if b_prev is None:
                b_prev = fb.uniform(geo["walk"])
            belief, _ = fb.step(b_prev, feat, geo["walk"], geo["valid"], geo["vis"], geo["bins"], data["is_first"])
            self._task_behavior.actor.grid_override = belief
            try:
                actor = self._task_behavior.actor(feat)
            finally:
                self._task_behavior.actor.grid_override = None
        else:
            actor = self._task_behavior.actor(feat)
            belief = torch.softmax(self._wm.belief_logits(feat, mask), -1)
        act = actor.sample() if training else actor.mode()
        latent = {k: v.detach() for k, v in latent.items()}
        new_state = (latent, act.detach(), belief.detach()) if filt else (latent, act.detach())
        return act.argmax(-1).cpu().numpy(), new_state, belief.cpu().numpy()

    # -------------------------------------------------------------------------- learning
    def train_step(self, batch: dict[str, np.ndarray], world_model: bool = True, actor: bool = True) -> dict:
        """One update from a replay batch. ``world_model=False`` keeps the world model frozen and trains
        only the actor-critic (matched-arm experiment); ``actor=False`` trains only the world model."""
        metrics: dict = {}
        batch = dict(batch)
        layouts = batch.pop("layout", None)  # map names (strings): not a tensor input; used by the coverage bonus only
        sources = batch.pop("src", None)  # optional per-sequence source tag (0 store, 1 own play), diagnostics only
        filt = self._wm.belief_kind == "filter"
        if filt:
            assert layouts is not None, "the filtered belief needs each sequence's map (RoundReplay.sample provides it)"
            self._wm._geo_input = (layouts, np.asarray(batch["pose"]))
        if world_model:
            post, _, m = self._wm._train(batch)
            metrics.update(m)
            beliefs = self._wm.last_beliefs if filt else None
        else:
            with torch.no_grad():
                data = self._wm.preprocess(batch)
                embed = self._wm.encoder(data)
                post, _ = self._wm.dynamics.observe(embed, data["action"], data["is_first"])
                post = {k: v.detach() for k, v in post.items()}
                beliefs = None
                if filt and actor:
                    beliefs = self._wm.filter_sequence(self._wm.dynamics.get_feat(post), data["is_first"], layouts, batch["pose"])[0]
        if actor:
            m = torch.as_tensor(np.asarray(batch["belief_mask"], np.float32), device=self._config.device)  # [B, 1, K]
            B, T = np.asarray(batch["is_first"]).shape
            dev = self._config.device
            clock = torch.as_tensor(np.asarray(batch["clock"], np.float32), device=dev)  # [B, T, 2]
            is_first = torch.as_tensor(np.asarray(batch["is_first"], np.float32), device=dev)
            # Imagination starts: by default every posterior state of the chunk. With actor_burnin > 0, the first
            # steps of a chunk that starts mid-round (latent without memory, a state the policy never meets in
            # play) are left out, as for the belief loss.
            keep = belief_mask(is_first, clock, int(getattr(self._config, "actor_burnin", 0))).reshape(B * T) > 0
            starts = {k: v.reshape((B * T,) + v.shape[2:])[keep][None] for k, v in post.items()}  # [1, N, ...]
            self._task_behavior.actor.mask = m.expand(B, T, -1).reshape(B * T, -1)[keep]
            if getattr(self._config, "finite_horizon", False):
                self._task_behavior.steps_left = torch.round(clock[..., 0] * C.ROUND_STEPS).reshape(B * T)[keep]
            else:
                self._task_behavior.steps_left = None
            cb = getattr(self._config, "coverage_bonus", None) or {}
            use_cov = float(cb.get("scale", 0.0)) > 0
            kappa = float(getattr(self._config, "exposure_penalty", 0.0) or 0.0)
            if kappa > 0:
                assert "exposure" in self._wm.heads, "exposure_penalty needs the exposure head (config exposure_head)"
            stats: dict = {}
            src_np = None
            if sources is not None:  # per-sequence data source (0 scripted store, 1 own play): imagined rewards per source
                src_np = np.repeat(np.asarray(sources), T)[keep.cpu().numpy()]
            if use_cov:
                # Seeker coverage bonus, computed (not predicted) along each imagined trajectory: visitation history at
                # the start from the replayed round's own positions; imagined own positions exactly, from the game's
                # movement and wall rules (hideseek/camgame/kinematics.py), not decoded from the world model.
                from hideseek.camgame.kinematics import rollout, walls_for

                visit0 = torch.as_tensor(np.asarray(batch["visit"], np.float32), device=dev).reshape(B * T, -1)[keep]
                keep_np = keep.cpu().numpy()
                pose = np.asarray(batch["pose"], np.float64).reshape(B * T, -1)[keep_np]  # own public pose at each start
                x0, y0 = pose[:, 0] * C.CANVAS_HALF, pose[:, 1] * C.CANVAS_HALF
                th0 = np.arctan2(pose[:, 2], pose[:, 3])
                frz0 = np.rint(np.asarray(batch["clock"], np.float64)[..., 1].reshape(B * T)[keep_np] * C.FREEZE_STEPS).astype(np.int64)
                assert layouts is not None, "the coverage bonus needs each sequence's map (RoundReplay.sample provides it)"
                walls = walls_for(np.repeat(np.asarray(layouts), T)[keep_np])

            def reward(f, s, a):
                feat = self._wm.dynamics.get_feat(s)
                tag = self._wm.heads["reward"](feat).mode()  # [H + 1, N, 1]; row h: reward for arriving at state h
                total = tag
                if src_np is not None:
                    per = tag[1:, :, 0].mean(0).detach().cpu().numpy()
                    for k, name in ((0, "store"), (1, "own")):
                        if (src_np == k).any():
                            stats[f"imag_tag_reward_{name}"] = float(per[src_np == k].mean())
                if use_cov:
                    acts = a.argmax(-1).cpu().numpy()  # [H + 1, N]; action h leads from state h to h + 1
                    # A predicted tag on arriving at state h + 1 freezes the Seeker from the next step, as in the game.
                    tag_ev = (tag[1:, :, 0] > 0.5).cpu().numpy()
                    xy = rollout(x0, y0, th0, acts[:-1], walls, C.SEEKER_SPEED, freeze0=frz0, tag_events=tag_ev)
                    bonus = coverage_bonus(torch.as_tensor(xy, dtype=tag.dtype, device=tag.device), visit0,
                                           float(cb["scale"]), int(cb["cap_cells"]), float(cb.get("cell_m", 2.0)))
                    stats["imag_bonus_mean"] = float(bonus.mean())
                    stats["imag_tag_freezes"] = float(tag_ev.any(0).mean())
                    total = total + bonus[..., None]
                if kappa > 0:
                    # Hider exposure penalty: kappa per step on which the Seeker's camera shows the Hider, predicted by
                    # the exposure head (the reward head stays tags only).
                    pe = torch.sigmoid(self._wm.heads["exposure"](feat).float())[..., None].to(tag.dtype)
                    stats["imag_exposure_mean"] = float(pe[1:].mean())
                    total = total - kappa * pe
                return total

            if filt:
                from dreamer.camgame_filter import geometry_xyth
                from hideseek.camgame.kinematics import walls_for

                keep_np = keep.cpu().numpy()
                pose_s = np.asarray(batch["pose"], np.float64).reshape(B * T, -1)[keep_np]
                names = np.repeat(np.asarray([str(l) for l in layouts]), T)[keep_np]
                xs, ys = pose_s[:, 0] * C.CANVAS_HALF, pose_s[:, 1] * C.CANVAS_HALF
                ths = np.arctan2(pose_s[:, 2], pose_s[:, 3])
                fb = self._wm.heads["belief"]
                geo0 = geometry_xyth(names, xs, ys, ths, fb.role, fb.n_bearing, dev)
                frz_s = (np.rint(np.asarray(batch["clock"], np.float64)[..., 1].reshape(B * T)[keep_np] * C.FREEZE_STEPS).astype(np.int64)
                         if fb.role == C.SEEKER else np.zeros(len(names), np.int64))
                self._task_behavior.filter_ctx = {
                    "b0": beliefs.reshape(B * T, -1)[keep].detach(), "x": xs, "y": ys, "th": ths, "frz": frz_s,
                    "walls": walls_for(names), "names": names, "walk": geo0["walk"], "valid": geo0["valid"]}
            try:
                m = self._task_behavior._train(starts, reward)[-1]
            finally:
                self._task_behavior.filter_ctx = None
                self._task_behavior.actor.grid_override = None
            metrics.update(m)
            metrics.update(stats)
            metrics["imag_starts"] = float(keep.sum())
        self.updates += 1
        return {k: float(np.mean(v)) for k, v in metrics.items()}

    def share_world_model(self, wm: "BeliefWorldModel") -> None:
        """Use ``wm`` (another agent's world model) as this agent's world model everywhere: encoder and RSSM for
        acting, imagination, rewards and the belief the actor reads. Actor and critic stay this agent's own."""
        self._wm = wm
        self._task_behavior._world_model = wm
        self._task_behavior.actor._belief_head = (wm.heads["belief"],)

    def world_model_digest(self) -> str:
        """sha256 of the world model's weights (identifies a shared world model across checkpoints)."""
        import hashlib

        h = hashlib.sha256()
        for k, v in sorted(self._wm.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def save(self, path: str | pathlib.Path, extra: Optional[dict] = None) -> None:
        # actor_input is saved because state_dict cannot tell the belief and prior arms apart (identical shapes);
        # dreamer/camgame_provenance.py reads it back before building the actor.
        torch.save({"agent_state_dict": self.state_dict(), "updates": self.updates,
                    "actor_input": self._config.actor_input, **(extra or {})}, path)

    def load(self, path: str | pathlib.Path, strict: bool = True) -> dict:
        ck = torch.load(path, map_location=self._config.device)
        self.load_state_dict(ck["agent_state_dict"], strict=strict)
        self.updates = int(ck.get("updates", 0))
        return ck
