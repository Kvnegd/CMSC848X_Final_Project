"""scripts/viz/minds_eye.py: record a tiny Dreamer episode, render frames offline (AGENTS.md §8)."""

from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest

from hideseek.env import constants as C
from tests.test_evaluate import TINY, _tiny_dreamer_ckpt

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("minds_eye", ROOT / "scripts" / "viz" / "minds_eye.py")
me = importlib.util.module_from_spec(spec)
spec.loader.exec_module(me)


def test_preset_of_seed_follows_the_eval_list() -> None:
    from hideseek.eval.evaluate import eval_episodes

    assert all(me.preset_of_seed(s) == p for s, p in eval_episodes())


def test_kde_integrates_to_one_and_peaks_at_the_samples() -> None:
    pts = np.array([[2.0, -1.0]] * 10 + [[np.nan, np.nan]])
    dens = me.kde(pts)
    assert dens.sum() * me.KDE_CELL_M**2 == pytest.approx(1.0, abs=0.02)
    iy, ix = np.unravel_index(dens.argmax(), dens.shape)
    assert abs(me._GX[ix] - 2.0) <= me.KDE_CELL_M and abs(me._GX[iy] + 1.0) <= me.KDE_CELL_M
    assert me.kde(np.full((3, 2), np.nan)).max() == 0


def test_record_and_render(tmp_path: pathlib.Path) -> None:
    ckpt = _tiny_dreamer_ckpt(tmp_path, "seeker.pt")
    npz = me.record(str(ckpt), "seeker", "scripted_medium", 10_200, ["hideseek", "ours"], tmp_path / "ep.npz",
                    device="cpu", dreamer_overrides=TINY)
    d = me.load_traj(npz)
    n = len(d["poses"])
    assert d["preset"] == "C" and d["poses"].shape == (n, 2, 3) and d["vis"].shape == (n, 2)
    assert d["post"].shape == (n, me.POST_SAMPLES, 2) and d["imag"].shape == (n, me.IMAG_STEPS, me.IMAG_CLOUD, 2)
    assert np.isfinite(d["post"][: n - 1]).all() and np.isnan(d["post"][n - 1]).all()  # no action at the last obs
    assert np.isfinite(d["imag"][0]).all() and np.isnan(d["imag"][n - 2, 1:]).all()  # rollouts stop at the end
    assert d["post"][5].std(0).sum() > 0  # posterior samples differ
    assert np.nanmax(np.abs(d["post"])) <= C.POS_NORM * 10
    again = me.load_traj(me.record(str(ckpt), "seeker", "scripted_medium", 10_200, ["hideseek", "ours"],
                                   tmp_path / "ep2.npz", device="cpu", dreamer_overrides=TINY))
    assert np.array_equal(again["poses"], d["poses"]) and np.allclose(again["post"], d["post"], equal_nan=True)
    png = me.render(npz, still=40)
    assert png.suffix == ".png" and png.stat().st_size > 10_000
    vid = me.render(npz, tmp_path / "ep.mp4", frames=(30, 34))
    assert vid.suffix in (".mp4", ".gif") and vid.stat().st_size > 1_000
