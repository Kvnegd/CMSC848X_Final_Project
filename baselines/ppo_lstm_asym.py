"""Asymmetric recurrent PPO (method ``ppo``, AGENTS.md §5): LSTM actor on obs28, omniscient critic.

* **Actor:** obs28 -> MLP -> LSTM -> logits over 9 actions. It sees ONLY the 28-dim public
  observation, so it is what runs at test time.
* **Critic:** an MLP on [obs28, priv_state16] (44 dims). It is used for training only. The joint
  state is Markov apart from the opponent bot's internal state, so the critic needs no memory.
* CleanRL-style training loop (ppo_atari_lstm): GAE, clipped surrogate, minibatches of whole env
  sequences that are replayed through the LSTM from the rollout's initial state.
* Time-limit ends are not terminal (AGENTS.md §3.8). On truncation the reward is bootstrapped
  with gamma * V(final obs, final priv).
* Defaults follow §5: gamma 0.998, lambda 0.95, clip 0.2, lr 3e-4.

Run:
  pixi run python baselines/ppo_lstm_asym.py --role seeker --opponent scripted_medium \
      --total-steps 500000 --seed 0 --logdir runs/s1/ppo/seeker/s0
Outputs: TensorBoard events, ``ppo_final.pt`` (plus ``ppo_{step}.pt`` snapshots) and
``throughput.json`` in the logdir.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from hideseek.env import constants as C  # noqa: E402
from hideseek.env.adapters.single_agent import SingleAgentEnv  # noqa: E402

ACTOR_INPUT_DIM: int = C.OBS_DIM  # 28: the actor never receives privileged data
CRITIC_INPUT_DIM: int = C.OBS_DIM + C.PRIV_STATE_DIM  # 44


@dataclass
class PPOConfig:
    """Hyper-parameters (AGENTS.md §5)."""

    role: str = "seeker"
    opponent: str = "scripted_medium"
    total_steps: int = 500_000
    num_envs: int = 16
    num_steps: int = 128
    gamma: float = 0.998
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    anneal_lr: bool = True
    update_epochs: int = 4
    num_minibatches: int = 4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    critic_hidden: int = 256
    seed: int = 0
    device: str = "cuda:0"
    logdir: str = "runs/ppo"
    save_every: int = 100_000  # env steps between ppo_{step}.pt snapshots (0 = off)


def _layer(i: int, o: int, std: float = float(np.sqrt(2))) -> nn.Linear:
    lin = nn.Linear(i, o)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.constant_(lin.bias, 0.0)
    return lin


class Actor(nn.Module):
    """Recurrent policy on the public observation only (input dim = ACTOR_INPUT_DIM)."""

    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(_layer(ACTOR_INPUT_DIM, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh())
        self.lstm = nn.LSTM(hidden, hidden)
        for name, param in self.lstm.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name:
                nn.init.orthogonal_(param, 1.0)
        self.head = _layer(hidden, C.NUM_ACTIONS, std=0.01)
        self.hidden = hidden

    def initial_state(self, n: int, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """Zero (h, c) LSTM state for ``n`` envs."""
        z = torch.zeros(1, n, self.hidden, device=device)
        return (z, z.clone())

    def forward(self, obs: torch.Tensor, state: tuple, done: torch.Tensor) -> tuple[torch.Tensor, tuple]:
        """Logits for a sequence.

        Args:
            obs: float32[T * N, 28] (time-major, flattened).
            state: (h, c), each [1, N, hidden], the state before the first step.
            done: float32[T * N]; 1 where the observation starts a new episode (state reset first).

        Returns:
            (logits [T * N, 9], final state).
        """
        assert obs.shape[-1] == ACTOR_INPUT_DIM, f"actor expects {ACTOR_INPUT_DIM} dims, got {obs.shape}"
        n = state[0].shape[1]
        x = self.encoder(obs).reshape(-1, n, self.hidden)
        d = done.reshape(-1, n)
        outs = []
        h, c = state
        for t in range(x.shape[0]):
            keep = (1.0 - d[t]).view(1, -1, 1)
            out, (h, c) = self.lstm(x[t].unsqueeze(0), (keep * h, keep * c))
            outs.append(out)
        return self.head(torch.cat(outs).reshape(-1, self.hidden)), (h, c)

    def step(self, obs: torch.Tensor, state: tuple, done: torch.Tensor) -> tuple[torch.Tensor, tuple]:
        """One step for N envs: obs float32[N, 28], done float32[N] (1 = new episode)."""
        return self.forward(obs, state, done)


class Critic(nn.Module):
    """Omniscient value function on [obs28, priv_state16] (training only)."""

    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(_layer(CRITIC_INPUT_DIM, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh(),
                                 _layer(hidden, 1, std=1.0))

    def forward(self, obs: torch.Tensor, priv_state: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, priv_state], dim=-1)
        assert x.shape[-1] == CRITIC_INPUT_DIM
        return self.net(x).squeeze(-1)


class VecEnv:
    """N SingleAgentEnvs with immediate auto-reset. Privileged state is returned separately."""

    def __init__(self, cfg: PPOConfig) -> None:
        self.envs = [SingleAgentEnv(cfg.role, cfg.opponent) for _ in range(cfg.num_envs)]
        self._seeds = np.random.default_rng(cfg.seed)

    def _reset(self, i: int):
        return self.envs[i].reset(seed=int(self._seeds.integers(2**63 - 1)))

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        steps = [self._reset(i) for i in range(len(self.envs))]
        return np.stack([s.obs for s in steps]), np.stack([s.priv["priv_state"] for s in steps])

    def step(self, actions: np.ndarray):
        """Returns obs, priv, reward, done, terminal, final_obs, final_priv, infos (per env)."""
        n = len(self.envs)
        obs = np.empty((n, C.OBS_DIM), np.float32)
        priv = np.empty((n, C.PRIV_STATE_DIM), np.float32)
        rew = np.empty(n, np.float32)
        done = np.zeros(n, bool)
        term = np.zeros(n, bool)
        final_obs = np.zeros((n, C.OBS_DIM), np.float32)
        final_priv = np.zeros((n, C.PRIV_STATE_DIM), np.float32)
        infos = []
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            s = env.step(int(a))
            rew[i] = s.reward
            if s.is_last:
                done[i], term[i] = True, s.is_terminal
                final_obs[i], final_priv[i] = s.obs, s.priv["priv_state"]
                infos.append({"ep_len": env.core.t, "captured": s.is_terminal, "tag1": bool(s.obs[26] > 0.5)})
                s = self._reset(i)
            else:
                infos.append(None)
            obs[i], priv[i] = s.obs, s.priv["priv_state"]
        return obs, priv, rew, done, term, final_obs, final_priv, infos


def _set_aside_previous_attempt(logdir: pathlib.Path) -> None:
    """PPO has no resume. Numbered checkpoints are never overwritten: refuse a finished logdir, and move the
    files of an unfinished earlier attempt into ``prev_attempt_<UTC time>/`` before starting again."""
    if (logdir / "ppo_final.pt").exists():
        raise FileExistsError(f"{logdir / 'ppo_final.pt'} exists: this run is finished; use a new logdir")
    old = [f for f in logdir.iterdir() if f.is_file() and (f.name.startswith(("ppo_", "events.")) or
                                                           f.name == "throughput.json")]
    if old:
        dest = logdir / time.strftime("prev_attempt_%Y%m%dT%H%M%SZ", time.gmtime())
        dest.mkdir()
        for f in old:
            f.rename(dest / f.name)
        print(f"Moved {len(old)} files of an unfinished earlier attempt to {dest}")


def train(cfg: PPOConfig) -> dict:
    """Train and return a summary (also written to ``<logdir>/throughput.json``)."""
    from torch.utils.tensorboard import SummaryWriter

    device = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(cfg.seed)
    logdir = pathlib.Path(cfg.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    _set_aside_previous_attempt(logdir)
    from hideseek.runmeta import write_run_meta

    write_run_meta({**asdict(cfg), "task": f"hideseek_{cfg.role}"}, logdir, kind="ppo")
    writer = SummaryWriter(str(logdir))
    envs = VecEnv(cfg)
    actor, critic = Actor(cfg.hidden).to(device), Critic(cfg.critic_hidden).to(device)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=cfg.lr, eps=1e-5)

    N, T = cfg.num_envs, cfg.num_steps
    batch = N * T
    n_updates = max(1, cfg.total_steps // batch)
    obs_buf = torch.zeros(T, N, C.OBS_DIM, device=device)
    priv_buf = torch.zeros(T, N, C.PRIV_STATE_DIM, device=device)
    act_buf = torch.zeros(T, N, dtype=torch.long, device=device)
    logp_buf = torch.zeros(T, N, device=device)
    rew_buf = torch.zeros(T, N, device=device)
    done_buf = torch.zeros(T, N, device=device)  # 1 where obs_buf[t] starts an episode
    term_buf = torch.zeros(T, N, device=device)  # 1 where the step from obs_buf[t] terminated
    val_buf = torch.zeros(T, N, device=device)

    o, p = envs.reset()
    next_obs = torch.as_tensor(o, device=device)
    next_priv = torch.as_tensor(p, device=device)
    next_first = torch.ones(N, device=device)
    state = actor.initial_state(N, device)
    global_step, t_start = 0, time.perf_counter()
    ep_returns, ep_ret = [], np.zeros(N)
    captures: list[float] = []
    next_save = cfg.save_every if cfg.save_every else None
    shuffler = np.random.default_rng(cfg.seed)

    for update in range(1, n_updates + 1):
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.lr * (1.0 - (update - 1.0) / n_updates)
        init_state = (state[0].clone(), state[1].clone())
        for t in range(T):
            global_step += N
            obs_buf[t], priv_buf[t], done_buf[t] = next_obs, next_priv, next_first
            with torch.no_grad():
                logits, state = actor.step(next_obs, state, next_first)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                logp_buf[t], act_buf[t] = dist.log_prob(a), a
                val_buf[t] = critic(next_obs, next_priv)
            o, p, r_np, d, term, fo, fp, infos = envs.step(a.cpu().numpy())
            ep_ret += r_np
            r = torch.as_tensor(r_np, device=device)
            trunc = d & ~term
            if trunc.any():  # bootstrap time-limit ends with the critic on the final state
                with torch.no_grad():
                    v_final = critic(torch.as_tensor(fo, device=device), torch.as_tensor(fp, device=device))
                r = r + cfg.gamma * v_final * torch.as_tensor(trunc, device=device, dtype=torch.float32)
            rew_buf[t] = r
            term_buf[t] = torch.as_tensor(d, device=device, dtype=torch.float32)  # no bootstrap across ends
            next_obs, next_priv = torch.as_tensor(o, device=device), torch.as_tensor(p, device=device)
            next_first = torch.as_tensor(d, device=device, dtype=torch.float32)
            for i, info in enumerate(infos):
                if info is not None:
                    ep_returns.append(float(ep_ret[i]))
                    captures.append(float(info["captured"]))
                    ep_ret[i] = 0.0

        with torch.no_grad():
            next_value = critic(next_obs, next_priv)
            adv = torch.zeros_like(rew_buf)
            last = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nv = next_value if t == T - 1 else val_buf[t + 1]
                nonterm = 1.0 - term_buf[t]
                delta = rew_buf[t] + cfg.gamma * nv * nonterm - val_buf[t]
                last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
                adv[t] = last
            ret = adv + val_buf

        env_idx = np.arange(N)
        per_mb = N // cfg.num_minibatches
        for _ in range(cfg.update_epochs):
            shuffler.shuffle(env_idx)
            for start in range(0, N, per_mb):
                mb = env_idx[start : start + per_mb]
                mb_t = torch.as_tensor(mb, device=device)
                logits, _ = actor(obs_buf[:, mb_t].reshape(-1, C.OBS_DIM),
                                  (init_state[0][:, mb_t], init_state[1][:, mb_t]),
                                  done_buf[:, mb_t].reshape(-1))
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(act_buf[:, mb_t].reshape(-1))
                ratio = (new_logp - logp_buf[:, mb_t].reshape(-1)).exp()
                mb_adv = adv[:, mb_t].reshape(-1)
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg = torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                v = critic(obs_buf[:, mb_t].reshape(-1, C.OBS_DIM), priv_buf[:, mb_t].reshape(-1, C.PRIV_STATE_DIM))
                v_loss = 0.5 * ((v - ret[:, mb_t].reshape(-1)) ** 2).mean()
                loss = pg - cfg.ent_coef * dist.entropy().mean() + cfg.vf_coef * v_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), cfg.max_grad_norm)
                opt.step()

        sps = global_step / (time.perf_counter() - t_start)
        writer.add_scalar("charts/SPS", sps, global_step)
        writer.add_scalar("losses/policy", pg.item(), global_step)
        writer.add_scalar("losses/value", v_loss.item(), global_step)
        if ep_returns:
            writer.add_scalar("charts/episodic_return", float(np.mean(ep_returns[-50:])), global_step)
            writer.add_scalar("charts/capture_rate", float(np.mean(captures[-50:])), global_step)
        if next_save is not None and global_step >= next_save:
            save(logdir / f"ppo_{global_step}.pt", actor, critic, cfg)
            next_save += cfg.save_every

    wall = time.perf_counter() - t_start
    save(logdir / "ppo_final.pt", actor, critic, cfg)
    summary = {
        "role": cfg.role, "opponent": cfg.opponent, "device": str(device), "num_envs": N, "num_steps": T,
        "env_steps": global_step, "wall_s": wall, "env_steps_per_s": global_step / wall,
        "episodes": len(ep_returns), "mean_return_last50": float(np.mean(ep_returns[-50:])) if ep_returns else None,
        "capture_rate_last50": float(np.mean(captures[-50:])) if captures else None,
        "gpu_name": torch.cuda.get_device_name() if device.type == "cuda" else None,
    }
    (logdir / "throughput.json").write_text(json.dumps(summary, indent=2))
    writer.close()
    return summary


def save(path: pathlib.Path, actor: Actor, critic: Critic, cfg: PPOConfig) -> None:
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "config": asdict(cfg),
                "actor_input_dim": ACTOR_INPUT_DIM, "critic_input_dim": CRITIC_INPUT_DIM}, path)


def load_actor(path: str | pathlib.Path, device: str = "cpu") -> Actor:
    """Load only the actor (test-time policy) from a checkpoint; the critic is discarded."""
    ckpt = torch.load(path, map_location=device)
    assert ckpt["actor_input_dim"] == ACTOR_INPUT_DIM
    actor = Actor(ckpt["config"]["hidden"]).to(device)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()
    return actor


def parse_args(argv: Optional[list[str]] = None) -> PPOConfig:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in asdict(PPOConfig()).items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k.replace('_', '-')}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        else:
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    return PPOConfig(**vars(ap.parse_args(argv)))


if __name__ == "__main__":
    summary = train(parse_args())
    print(json.dumps(summary, indent=2))
