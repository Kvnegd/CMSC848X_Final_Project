# Vendored NM512/dreamerv3-torch

- Upstream: https://github.com/NM512/dreamerv3-torch
- Commit: `6ef8646d807cd10ce0c88e10a7e943211e7fc44c` (2026-03-08, "Merge pull request #81 from Ruicky8/patch-1")
- License: MIT (`LICENSE`, kept verbatim)
- Imported with `git archive 6ef8646`. Dropped: `imgs/` (README figures only, 2.8 MB).
- The dependencies we use are pinned in the repo's `pixi.toml` (AGENTS.md §7.1). `requirements.txt` is upstream's file, kept for reference only.

The vendored tree is byte-identical to upstream in the vendoring commit. Every later change is
listed below, by AGENTS.md §7.2 patch point. Nothing outside these points may be edited.

## Patches
Every edit is marked in the code with a `HIDESEEK PATCH <n>` comment (`grep -n "HIDESEEK PATCH" dreamer/nm512/*.py`).
Our own code lives outside this directory: `dreamer/hideseek_suite.py` and `configs/hideseek.yaml`.

| # | File | Function | Change | Reason |
|---|---|---|---|---|
| 1 | `models.py` | `WorldModel.preprocess` | `obs["image"] / 255` only `if "image" in obs` | Our observations are vector-only; upstream assumes an image key. |
| 2 | `tools.py` | `simulate` | `cache[id].get("image")`, and `logger.video("eval_policy", ...)` only when it is not None | Same: no images, so no policy videos. |
| 3 | `dreamer.py` | `make_env` | New suite `hideseek`: `hideseek_suite.make_env(task, config, mode, id)` (imported from `dreamer/`, one level up), wrapped in upstream `OneHotAction` | Tasks `hideseek_seeker` / `hideseek_hider`. The opponent comes from `config.opponent`. Train envs carry `priv_*` keys; eval envs strip them (AGENTS.md §6.4). |
| 3 | `dreamer.py` | `__main__` (config loading) | After reading `configs.yaml`, also merge the blocks of `<repo>/configs/hideseek.yaml` | `--configs hideseek ours debug_cpu` must resolve our blocks (AGENTS.md §7.4, §7.5). Upstream blocks are untouched. |
| 4 | `models.py` | module level + `WorldModel.__init__` | New `OpponentHead` (§7.3), registered as `heads["opponent"]` when `aux_mode != off`, **before** `self._model_opt` collects parameters. With `aux_input: stoch` its input is z only (`dyn_stoch * dyn_discrete`). | The optimizer collects parameters at construction, so the head must exist first. |
| 5 | `models.py` | module level + `WorldModel._train` | The generic `-log_prob` head loop skips `opponent`. New helpers `aux_burnin_mask`, `aux_head_input` (detached in `probe` mode) and `aux_loss_and_metrics`. `model_loss.mean() + beta_aux * L_aux` is optimized. Logs `aux_loss`, `aux_rmse_occ_m` and `aux_rmse_vis_m`. | §7.3: `w_t = 1[s_t >= aux_burnin] * (1 + priv_is_occluded_t)`, `L = Σ w‖ŷ−y‖² / max(Σw, 1)`. In probe mode no gradient reaches the RSSM. The logged `model_loss` now includes `beta_aux * L_aux`. |
| 6 | `networks.py` | `MultiEncoder.__init__`, `MultiDecoder.__init__` | Assert that no selected key starts with `priv_` | Leakage invariants §6.1 and §6.2 (a second line of defence behind the explicit `mlp_keys` allow-list). |
| 7 | `tools.py` | `sample_episodes` | New `align_episode_starts=False` argument: when True, chunks start at index 0 of an episode | Optional ablation. The default keeps upstream behaviour. |
| 7 | `dreamer.py` | `make_dataset` | Pass `config.align_episode_starts` through (default False) | Wiring for the flag above. |
| 8 | `dreamer.py` | `main` (+ new `_build_agent`) | (a) Agent construction and loading factored into `_build_agent`. (b) `init_from`: when `logdir` has no `latest.pt`, load weights only from a checkpoint and keep the configured `pretrain` count (`pretrain=0` skips it). (c) `prefill_policy: agent` builds and loads the agent before prefill and samples prefill actions from `agent._policy(..., training=True)`, with no updates, instead of random actions; the agent's step counter is then caught up. (d) Every `ckpt_every` env steps, `latest.pt` is also saved as `ckpt_{step}.pt`. (e) `save_gen: gen{k}_{role}` writes `<logdir>/gen{k}_{role}.pt` at the end. (f) Added 2026-12-04: `main` writes `<logdir>/run_meta.json` through `hideseek.runmeta.write_run_meta` (a resume appends to `run_meta_resumes.jsonl`). Numbered checkpoints are never overwritten: an existing `ckpt_{step}.pt` is kept, and `main` refuses to start if the `save_gen` file already exists. (g) Added 2026-12-04: `wm_warmup_updates` world-model-only updates (`agent._wm._train`) after the prefill on a fresh run (not when resuming from `latest.pt`), for Stage 2. (h) Added 2026-12-05: `init_from` loads through `hideseek.ckpt_compat.load_agent_state_dict`, so a checkpoint saved with `torch.compile` (`_orig_mod.` keys) warm-starts an uncompiled agent and vice versa. | Stage 1 snapshots and Stage 2 initialisation (AGENTS.md §9). Resuming from `latest.pt` behaves as upstream. |
| 10 | `networks.py`, `models.py` | `MultiEncoder.__init__`, `MultiDecoder.__init__`, `WorldModel.__init__` | New `device="cuda"` argument on `MultiEncoder`/`MultiDecoder`, passed to their inner `MLP`. `WorldModel` passes `device=config.device`. | Upstream built the encoder/decoder `MLP`s with `MLP`'s default `device="cuda"`, so `device: cpu` still needed CUDA (failed on macOS / CPU-only machines). Approved 2026-11-26 as an extra patch point (AGENTS.md §7.2). Verified with `CUDA_VISIBLE_DEVICES=""` (`debug_cpu` CLI run + tests). |
| 9 | `models.py` | `ImagBehavior` | **Not applied; dropped 2026-12-04.** `dv3_pc` privileged critic (missed its Nov 30 gate; future work, `docs/PRELAUNCH_PLAN.md` change 7) | `critic_priv` exists in the config but is never read. |

New config keys (all in `configs/hideseek.yaml`; read with `getattr` defaults so upstream configs still work):
`aux_mode`, `aux_input`, `beta_aux`, `aux_burnin`, `align_episode_starts`, `critic_priv`, `opponent`, `ckpt_every`, `save_gen`, `init_from`, `prefill_policy`, `wm_warmup_updates`. Stage 2 opponents (`opponent: ckpt:<path> | pool:<dir>`) are resolved in `dreamer/hideseek_suite.py` (patch 3 glue) by `hideseek/selfplay/opponent_pool.py`; no vendored file changes for them.
