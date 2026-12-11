"""Which policy is in a checkpoint? Resolve role, actor input and model config before building it.

A ``CamAgent`` checkpoint stores weights, not the Python ``BeliefActor.input_mode``: the belief and prior arms
have identical parameter shapes, so building every checkpoint from one default config (``actor_input: belief``)
silently turns a prior-arm checkpoint into a belief actor. This module resolves each checkpoint independently:

1. **Claims** about ``actor_input`` and ``role`` are collected from the checkpoint's own metadata
   (``actor_input``, ``arm``, ``role``, written by the trainers) and from the run that wrote it
   (``run_meta.json`` in the checkpoint's directory, or in the parent of a self-play ``gens/`` directory:
   ``config.actor_input``, ``arm``, ``role``), plus the role in a self-play file name
   (``latest_<role>.pt``, ``gen<k>_<role>.pt``).
2. Conflicting claims raise :class:`ProvenanceError`. Missing claims raise too, unless a documented
   per-checkpoint **override** supplies the value (for older artifacts without provenance); an override that
   contradicts recorded metadata also raises. Nothing ever defaults to ``belief``.
3. The model config is rebuilt from the recorded config block names (checkpoint ``configs``, else the run's
   ``args.configs``, else ``["camgame"]``) with the resolved ``actor_input``; the weights are then loaded with
   ``strict=True`` (a wrong architecture fails) and the built actor's ``input_mode`` is asserted.

The returned record (path, sha256, role, actor input, sources, run, training seed, world-model identity) is
what evaluations store for every learned side.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from hideseek.camgame import constants as C

ROLE_FILE = re.compile(r"^(?:latest|gen\d+)_(seeker|hider)\.pt$")


class ProvenanceError(ValueError):
    """A checkpoint's role / actor input is missing, ambiguous or contradicted."""


@dataclass
class Provenance:
    path: str
    sha256: str
    role: str
    actor_input: str
    configs: list[str]
    sources: dict[str, list[str]] = field(default_factory=dict)  # field -> where the value came from
    run_meta: Optional[str] = None
    run_kind: Optional[str] = None
    training_seed: Optional[int] = None
    updates: Optional[int] = None
    commit: Optional[str] = None
    world_model: Optional[dict[str, Any]] = None  # checkpoint the frozen world model came from (arms), else self
    override: Optional[dict[str, str]] = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: str | pathlib.Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def find_run_meta(ckpt: pathlib.Path) -> Optional[pathlib.Path]:
    """``run_meta.json`` of the run that wrote ``ckpt`` (its directory, or the parent of ``gens/``)."""
    for d in (ckpt.parent, ckpt.parent.parent if ckpt.parent.name == "gens" else None):
        if d is not None and (d / "run_meta.json").exists():
            return d / "run_meta.json"
    return None


def parse_override(spec: str) -> tuple[str, dict[str, str]]:
    """``PATH:actor_input=prior[,role=seeker][,configs=camgame+small]`` -> (PATH, {...}); ``configs`` names the
    config blocks (``+``-separated) when neither the checkpoint nor its run records them. Documented in
    scripts/camgame/evaluate.py."""
    path, _, kv = spec.rpartition(":")
    if not path or not kv:
        raise ValueError(f"override must look like PATH:actor_input=prior[,role=seeker], got {spec!r}")
    out = {}
    for item in kv.split(","):
        k, _, v = item.partition("=")
        if k not in ("actor_input", "role", "configs") or not v:
            raise ValueError(f"bad override item {item!r} in {spec!r}")
        out[k] = v
    return path, out


def _ckpt_meta(path: pathlib.Path) -> dict[str, Any]:
    import torch

    ck = torch.load(path, map_location="cpu")
    return {k: v for k, v in ck.items() if k != "agent_state_dict"}


def _decide(name: str, claims: dict[str, list[str]], override: Optional[str], allowed: tuple[str, ...], path: str) -> str:
    values = {v for v in claims if v is not None}
    bad = values - set(allowed)
    if bad:
        raise ProvenanceError(f"{path}: unknown {name} {sorted(bad)} from {claims}")
    if len(values) > 1:
        raise ProvenanceError(f"{path}: conflicting {name}: {claims}")
    if override is not None:
        if override not in allowed:
            raise ProvenanceError(f"{path}: override {name}={override!r} not in {allowed}")
        if values and override not in values:
            raise ProvenanceError(f"{path}: override {name}={override} contradicts recorded metadata {claims}")
        return override
    if not values:
        raise ProvenanceError(f"{path}: no recorded {name}; pass a per-checkpoint override "
                              f"(--override {path}:{name}=...) after checking how it was trained")
    return values.pop()


def resolve(path: str | pathlib.Path, expect_role: Optional[str] = None,
            override: Optional[dict[str, str]] = None, root: Optional[pathlib.Path] = None) -> Provenance:
    """Resolve one checkpoint's role, actor input and config (see module docstring)."""
    p = pathlib.Path(path)
    if root is not None and not p.is_absolute():
        p = root / p
    meta = _ckpt_meta(p)
    rm_path = find_run_meta(p)
    rm = json.loads(rm_path.read_text()) if rm_path else {}
    cfg = rm.get("config") if isinstance(rm.get("config"), dict) else {}
    override = dict(override or {})

    ai: dict[str, list[str]] = {}
    role: dict[str, list[str]] = {}

    def claim(d: dict, value: Any, source: str) -> None:
        if value is not None:
            d.setdefault(str(value), []).append(source)

    claim(ai, meta.get("actor_input"), "checkpoint:actor_input")
    claim(ai, meta.get("arm"), "checkpoint:arm")
    if rm_path is not None:
        claim(ai, cfg.get("actor_input"), f"{rm_path.name}:config.actor_input")
        claim(ai, rm.get("arm"), f"{rm_path.name}:arm")
    claim(role, meta.get("role"), "checkpoint:role")
    if rm_path is not None:
        claim(role, rm.get("role") or (rm.get("args") or {}).get("role"), f"{rm_path.name}:role")
    m = ROLE_FILE.match(p.name)
    if m:
        claim(role, m.group(1), "file name")
    actor_input = _decide("actor_input", ai, override.get("actor_input"), ("belief", "prior"), str(p))
    role_name = _decide("role", role, override.get("role"), C.ROLE_NAMES, str(p))
    if expect_role is not None and role_name != expect_role:
        raise ProvenanceError(f"{p}: a {role_name} checkpoint cannot play the {expect_role}")

    configs = meta.get("configs") or (rm.get("args") or {}).get("configs")
    cfg_src = "checkpoint:configs" if meta.get("configs") else ("run_meta:args.configs" if configs else None)
    if "configs" in override:
        if configs and override["configs"].split("+") != list(configs):
            raise ProvenanceError(f"{p}: override configs={override['configs']} contradicts recorded {configs}")
        configs, cfg_src = override["configs"].split("+"), cfg_src or "override"
    cfg_src = cfg_src or "default ['camgame'] (checked by strict load)"
    configs = [c for c in (configs or ["camgame"]) if not str(c).startswith("arm_")]  # the arm block only sets actor_input
    seed = meta.get("seed", (rm.get("args") or {}).get("seed"))
    wm = None
    if rm.get("kind") in ("arm", "matched") or meta.get("wm_checkpoint"):
        wm_path = meta.get("wm_checkpoint") or rm.get("wm_checkpoint")
        sha = meta.get("wm_sha256") or rm.get("wm_sha256")
        if sha is None and wm_path:
            q = pathlib.Path(wm_path)
            for base in ([root] if root is not None else []) + [p.parents[i] for i in range(len(p.parents))]:
                cand = q if q.is_absolute() else base / q
                if cand.exists():
                    sha = sha256_file(cand)
                    break
        wm = {"path": wm_path, "sha256": sha}
    return Provenance(
        path=str(p), sha256=sha256_file(p), role=role_name, actor_input=actor_input, configs=list(configs),
        sources={"actor_input": [s for v in ai.values() for s in v] or ["override"],
                 "role": [s for v in role.values() for s in v] or ["override"], "configs": [cfg_src]},
        run_meta=str(rm_path) if rm_path else None, run_kind=rm.get("kind") or ("tracker" if rm_path else None),
        training_seed=int(seed) if seed is not None else None, updates=meta.get("updates"), commit=meta.get("commit"),
        world_model=wm, override=override or None,
    )


def load_agent(prov: Provenance, **config_overrides: Any):
    """Build the ``CamAgent`` this checkpoint was trained as and load its weights strictly."""
    from dreamer.camgame_agent import CamAgent, load_config

    cfg = load_config(prov.configs, actor_input=prov.actor_input, **{"role": prov.role, **config_overrides})
    ag = CamAgent(cfg)
    ag.load(prov.path, strict=True)
    ag.eval()
    mode = ag._task_behavior.actor.input_mode
    if mode != prov.actor_input:
        raise ProvenanceError(f"{prov.path}: built actor reads {mode!r}, resolved {prov.actor_input!r}")
    return ag
