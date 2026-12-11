"""Run traceability: ``<logdir>/run_meta.json`` (docs/LAB_RUNBOOK.md, "Traceability").

Written once at the start of every training run (NM512 via ``dreamer.main`` patch 8, PPO via
``baselines/ppo_lstm_asym.py``). A resumed run keeps its original ``run_meta.json`` and appends one
line per resume to ``run_meta_resumes.jsonl``. Evaluation JSONs copy the file of the checkpoint they
score (:func:`find_run_meta`).

Not part of the env core: it may read git, the host and CUDA, never privileged game state.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import socket
import subprocess
import sys
from typing import Any, Mapping, Optional

ROOT = pathlib.Path(__file__).resolve().parents[1]
META_NAME = "run_meta.json"
RESUME_NAME = "run_meta_resumes.jsonl"
FREEZE_TAG = "env-v3"


def _git(*args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_info() -> dict:
    """Commit, exact tag (or None), branch, dirty flag, and whether hideseek/env differs from env-v3."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    env_diff = _git("diff", "--name-only", FREEZE_TAG, "--", "hideseek/env")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "tag": _git("describe", "--tags", "--exact-match", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
        "env_matches_freeze_tag": None if env_diff is None else env_diff == "",
    }


def gpu_name() -> Optional[str]:
    """Name of the first visible CUDA device, or None (no torch import cost if torch is absent)."""
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 - metadata only
        return None


def _jsonable(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, Mapping):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return str(v)


def infer_method(config: Mapping[str, Any]) -> Optional[str]:
    """``ours`` / ``dv3`` from ``aux_mode`` unless the launcher set ``HIDESEEK_METHOD``."""
    if os.environ.get("HIDESEEK_METHOD"):
        return os.environ["HIDESEEK_METHOD"]
    return {"grad": "ours", "probe": "dv3"}.get(str(config.get("aux_mode", "")))


def pool_contents(opponent: str, opp_role: Optional[str] = None) -> Optional[list]:
    """For ``pool:<dir>`` / ``ckpt:<path>`` opponents, the checkpoint files involved (name, bytes, mtime).

    For a pool, only the opponent role's generations when ``opp_role`` is given (the pool reads only those).
    """
    if not opponent or ":" not in opponent:
        return None
    kind, path = opponent.split(":", 1)
    p = pathlib.Path(path)
    pattern = f"gen*_{opp_role}.pt" if opp_role else "gen*_*.pt"
    files = sorted(p.glob(pattern)) if kind == "pool" and p.is_dir() else [p] if p.exists() else []
    return [{"file": str(f), "bytes": f.stat().st_size, "mtime": f.stat().st_mtime} for f in files]


def build_run_meta(config: Mapping[str, Any], logdir: pathlib.Path, kind: str) -> dict:
    """Everything ``run_meta.json`` records (see the module docstring)."""
    cfg = _jsonable(dict(config))
    task = str(cfg.get("task", ""))
    role = cfg.get("role") or (task.split("_", 1)[1] if task.startswith("hideseek_") else None)
    meta = {
        "kind": kind,
        "logdir": str(logdir),
        "method": "ppo" if kind == "ppo" else infer_method(cfg),
        "role": role,
        "seed": cfg.get("seed"),
        "start_time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pid": os.getpid(),
        "argv": sys.argv,
        "force_override": os.environ.get("HIDESEEK_FORCE") == "1",
        "git": git_info(),
        "init_from": cfg.get("init_from") or None,
        "opponent": cfg.get("opponent"),
        "opponent_pool": pool_contents(str(cfg.get("opponent", "")),
                                       {"seeker": "hider", "hider": "seeker"}.get(str(role))),
        "config": cfg,
    }
    return meta


def write_run_meta(config: Mapping[str, Any], logdir: str | pathlib.Path, kind: str = "dreamer") -> pathlib.Path:
    """Write ``run_meta.json`` on the first start; on a resume append to ``run_meta_resumes.jsonl``."""
    logdir = pathlib.Path(logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    meta = build_run_meta(config, logdir, kind)
    path = logdir / META_NAME
    if path.exists():
        with (logdir / RESUME_NAME).open("a") as f:
            f.write(json.dumps(meta) + "\n")
        return logdir / RESUME_NAME
    path.write_text(json.dumps(meta, indent=2))
    return path


def sidecar_path(checkpoint: str | pathlib.Path) -> pathlib.Path:
    """``<dir>/<name>.run_meta.json``: the run_meta copy kept next to a checkpoint copied out of its logdir
    (Stage 2 ``gens/`` directory)."""
    p = pathlib.Path(checkpoint)
    return p.with_name(p.stem + "." + META_NAME)


def find_run_meta(checkpoint: str | pathlib.Path) -> Optional[dict]:
    """The run metadata of a checkpoint: its sidecar copy if present, else ``run_meta.json`` in its
    directory (or None)."""
    for p in (sidecar_path(checkpoint), pathlib.Path(checkpoint).parent / META_NAME):
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            continue
    return None
