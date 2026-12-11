"""Run traceability (hideseek/runmeta.py) and the lab launchers' dry-run plans (scripts/lab/)."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess

import pytest

from hideseek import runmeta

ROOT = pathlib.Path(__file__).resolve().parents[1]
LAB = ROOT / "scripts" / "lab"


def test_write_run_meta_once_then_append_resumes(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIDESEEK_METHOD", "ours")
    monkeypatch.setenv("HIDESEEK_FORCE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    cfg = {"task": "hideseek_hider", "seed": 2, "aux_mode": "grad", "opponent": "scripted_medium",
           "init_from": "", "logdir": pathlib.Path("/x")}
    p = runmeta.write_run_meta(cfg, tmp_path)
    assert p == tmp_path / runmeta.META_NAME
    meta = json.loads(p.read_text())
    assert meta["method"] == "ours" and meta["role"] == "hider" and meta["seed"] == 2
    assert meta["force_override"] is True and meta["cuda_visible_devices"] == "1"
    assert meta["init_from"] is None and meta["opponent"] == "scripted_medium" and meta["opponent_pool"] is None
    assert meta["config"]["logdir"] == "/x"  # non-JSON values are stringified
    assert set(meta["git"]) == {"commit", "tag", "branch", "dirty", "env_matches_freeze_tag"}
    assert re.fullmatch(r"[0-9a-f]{40}", meta["git"]["commit"])
    first = p.read_text()
    # A resume never overwrites run_meta.json; it appends a line.
    for _ in range(2):
        assert runmeta.write_run_meta(cfg, tmp_path) == tmp_path / runmeta.RESUME_NAME
    assert p.read_text() == first
    lines = (tmp_path / runmeta.RESUME_NAME).read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["seed"] == 2


def test_method_inferred_from_aux_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HIDESEEK_METHOD", raising=False)
    assert runmeta.infer_method({"aux_mode": "grad"}) == "ours"
    assert runmeta.infer_method({"aux_mode": "probe"}) == "dv3"


def test_pool_contents_and_find_run_meta(tmp_path: pathlib.Path) -> None:
    for name in ("gen1_hider.pt", "gen0_hider.pt", "notes.txt"):
        (tmp_path / name).write_bytes(b"x" * 3)
    pool = runmeta.pool_contents(f"pool:{tmp_path}")
    assert [pathlib.Path(f["file"]).name for f in pool] == ["gen0_hider.pt", "gen1_hider.pt"]
    assert all(f["bytes"] == 3 for f in pool)
    assert runmeta.pool_contents("scripted_medium") is None
    assert runmeta.find_run_meta(tmp_path / "gen1_hider.pt") is None
    runmeta.write_run_meta({"task": "hideseek_hider", "seed": 0}, tmp_path, kind="ppo")
    found = runmeta.find_run_meta(tmp_path / "gen1_hider.pt")
    assert found is not None and found["kind"] == "ppo" and found["method"] == "ppo"


def _dry_run(script: str, tmp_path: pathlib.Path, **env: str) -> str:
    full = {**os.environ, "DRY_RUN": "1", "FORCE": "1", "RUNS": str(tmp_path), **env}
    out = subprocess.run(["bash", str(LAB / script)], cwd=ROOT, env=full, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_stage1_dry_run_plan(tmp_path: pathlib.Path) -> None:
    text = _dry_run("launch_stage1.sh", tmp_path)
    runs = re.findall(r"^\s*\d+\. (\S+)\s+\[(.*?)\]", text, flags=re.M)
    names = [r[0] for r in runs]
    assert len(names) == 12 and len(set(names)) == 12
    # Seed 0 of both methods and both roles fill the first wave (4 slots: GPU 0, 1, 0, 1).
    assert set(names[:4]) == {f"s1/{m}/{r}/s0" for m in ("ours", "dv3") for r in ("seeker", "hider")}
    assert [r[1] for r in runs[:4]] == ["queued; slot 0", "queued; slot 1", "queued; slot 0", "queued; slot 1"]
    assert all(n.endswith("/s1") for n in names[4:8]) and all(n.endswith("/s2") for n in names[8:])
    assert text.count("--save_gen gen0_") == 12 and "CUDA_VISIBLE_DEVICES" in text
    # A finished run is skipped.
    done = tmp_path / "s1" / "ours" / "seeker" / "s0"
    done.mkdir(parents=True)
    (done / "gen0_seeker.pt").write_bytes(b"x")
    assert "s1/ours/seeker/s0  [skip: finished" in _dry_run("launch_stage1.sh", tmp_path)


def test_ppo_dry_run_plan(tmp_path: pathlib.Path) -> None:
    text = _dry_run("launch_ppo.sh", tmp_path)
    names = re.findall(r"^\s*\d+\. (\S+)", text, flags=re.M)
    assert sorted(names) == sorted(f"s1/ppo/{r}/s{s}" for r in ("seeker", "hider") for s in (0, 1, 2))
    assert "3 slots [cpu cpu cpu]" in text and text.count("--total-steps 1000000 --device cpu") == 6


def test_stage1_launcher_refuses_without_the_freeze_tag(tmp_path: pathlib.Path) -> None:
    env = {**os.environ, "DRY_RUN": "1", "FORCE": "0", "RUNS": str(tmp_path), "FREEZE_TAG": "no-such-tag-xyz"}
    out = subprocess.run(["bash", str(LAB / "launch_stage1.sh")], cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=60)
    assert out.returncode != 0 and "no-such-tag-xyz" in out.stderr
