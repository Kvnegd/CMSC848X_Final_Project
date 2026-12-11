"""Helpers for tests that touch the vendored NM512 code (tiny CPU models, real replay batches)."""

from __future__ import annotations

import collections
import importlib.util
import pathlib
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
NM512_DIR = ROOT / "dreamer" / "nm512"
for p in (str(ROOT / "dreamer"), str(NM512_DIR)):
    if p not in sys.path:
        sys.path.append(p)

import hideseek_suite  # noqa: E402  (dreamer/hideseek_suite.py)
import models  # noqa: E402  (NM512)
import networks  # noqa: E402  (NM512)
import tools  # noqa: E402  (NM512)
from parallel import Damy  # noqa: E402  (NM512)

PUBLIC_KEYS = ("lidar", "ego_pose", "ego_vel", "opp_rel", "opp_visible", "prep_timer", "is_injured", "tag_cooldown")


def load_nm512_dreamer():
    """Import dreamer/nm512/dreamer.py under a non-clashing module name."""
    name = "nm512_dreamer"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, NM512_DIR / "dreamer.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def tiny_config(*blocks: str, tmp: pathlib.Path, **over: Any):
    """`hideseek <blocks> debug_cpu` with a very small model so CPU tests are fast."""
    small = dict(
        device="cpu",
        compile=False,
        dyn_hidden=32,
        dyn_deter=32,
        dyn_stoch=4,
        dyn_discrete=4,
        units=32,
        encoder={"mlp_layers": 1, "mlp_units": 32},
        decoder={"mlp_layers": 1, "mlp_units": 32},
        actor={"layers": 1},
        critic={"layers": 1},
        reward_head={"layers": 1},
        cont_head={"layers": 1},
        batch_size=2,
        batch_length=40,
        envs=1,
        logdir=str(tmp),
    )
    small.update(over)
    cfg = hideseek_suite.load_config(["hideseek", *blocks, "debug_cpu"], **small)
    cfg.num_actions = 9
    cfg.traindir = tmp / "train_eps"
    cfg.evaldir = tmp / "eval_eps"
    return cfg


def make_envs(cfg, mode: str = "train", n: int = 1):
    dreamer = load_nm512_dreamer()
    return [dreamer.make_env(cfg, mode, i) for i in range(n)]


def collect(cfg, tmp: pathlib.Path, steps: int = 400):
    """Fill a replay cache with random-action episodes through NM512's own tools.simulate."""
    envs = [Damy(e) for e in make_envs(cfg, "train", 1)]
    cache: collections.OrderedDict = collections.OrderedDict()
    logger = tools.Logger(tmp, 0)
    rng = np.random.default_rng(0)

    def random_agent(o, d, s):
        import torch

        idx = rng.integers(9, size=len(d))
        action = torch.nn.functional.one_hot(torch.as_tensor(idx), 9).float()
        return {"action": action, "logprob": torch.zeros(len(d))}, None

    tools.simulate(random_agent, envs, cache, cfg.traindir, logger, limit=None, steps=steps)
    return cache, logger


def make_agent(cfg, tmp: pathlib.Path, cache=None):
    dreamer = load_nm512_dreamer()
    env = make_envs(cfg, "train", 1)[0]
    logger = tools.Logger(tmp, 0)
    dataset = dreamer.make_dataset(cache, cfg) if cache is not None else iter(())
    agent = dreamer.Dreamer(env.observation_space, env.action_space, cfg, logger, dataset).to(cfg.device)
    agent.requires_grad_(requires_grad=False)
    return agent, env
