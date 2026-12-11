Read AGENTS.md (also saved as CLAUDE.md) in full before doing anything. It is the authoritative spec. If anything below conflicts with it, AGENTS.md wins; if AGENTS.md is ambiguous, ask me instead of guessing.

Goal of this session: build the Phase 1 scaffold from AGENTS.md §12 for the repo gcrisolo/cmsc848x-hide-and-seek. Do NOT launch GPU training and do NOT write SLURM jobs that submit anything.

Work in this order. Make one commit per step on branch `scaffold/phase1`. The environment is managed by pixi (`pixi.toml` + `pixi.lock`): run `pixi install` once, then run every command through `pixi run` (never conda, venv or bare pip). Run `pixi run test` (`pytest -q`) before each commit, and stop to show me the diff summary at each CHECKPOINT.

1. Plan first. In plan mode, list the files you will create, the public API of `HideSeekCore` (reset/step signatures and the returned dicts per role), and any spec point you consider ambiguous. Wait for my OK.

2. Environment core (pure NumPy, Python 3.10): `hideseek/env/{constants,geometry,presets,perception,core}.py` exactly per AGENTS.md §3, covering:
   - presets A/B/C with the given wall rectangles
   - circle-vs-AABB axis-separated collision
   - vectorized analytical ray casting (16 fixed world-angle rays)
   - cone + ring + LOS visibility with the flags `ring_requires_los`, `seeker_blind_in_prep` and `los_reward_uses_ring`
   - heading slew (45°/step)
   - the tag-1/tag-2 logic with cooldown, burst and slow-down
   - rewards
   - the 28-dim observation in the exact index order of §3.7 (both dict and flat forms)
   - privileged keys
   - is_first/is_last/is_terminal semantics
   - seeded rejection-sampled spawns

   Tests: test_geometry, test_perception, test_dynamics, test_rewards and test_obs. Include:
   - `opp_rel == (0,0)` whenever `opp_visible == 0`
   - all obs values in their documented ranges
   - same seed gives an identical trajectory
   - time-limit end is not terminal
   - a hand-scripted tag-1-then-tag-2 sequence yields rewards +3 and +10 and terminates
   - test_speed (marked slow, `pixi run test-slow`): at least 10k joint steps/s
   CHECKPOINT.

3. Scripted bots: `hideseek/bots/{view,astar,seeker_bot,hider_bot}.py` per §4, with per-episode randomization and easy/medium/hard presets. Bots receive only a `BotView`. Tests:
   - a test that makes any bot access to the opponent's true state raise
   - over 200 seeded episodes, the medium Seeker bot captures a random-walk Hider more often than a random Seeker does
   - the medium Hider bot survives longer than a random Hider against the medium Seeker

   Then add `hideseek/env/adapters/{single_agent,gymnasium_env,nm512_env}.py`. The NM512 adapter uses the old gym 0.22 API: dict obs including `is_first`/`is_last`/`is_terminal`, a 4-tuple step, and reset returning obs only. Privileged keys are prefixed `priv_`. CHECKPOINT.

4. Vendor NM512/dreamerv3-torch at commit 6ef8646 into `dreamer/nm512/`, keeping its LICENSE. Create `PATCHES.md` and apply ONLY the patch points in AGENTS.md §7.2, items 1–8 (skip 9, the privileged critic, for now):
   - image-key guards
   - the `hideseek` suite in make_env plus `dreamer/hideseek_suite.py`
   - `OpponentHead`, registered before `_model_opt` is built
   - the weighted aux loss with the burn-in mask (§7.3), with `aux_mode` off/probe/grad and `aux_input` feat/stoch
   - the `priv_` assertions in MultiEncoder/MultiDecoder
   - the `align_episode_starts` sampler flag
   - checkpoint snapshots and `pretrain=0` on load

   Add `configs/hideseek.yaml` from §7.4 and merge it into NM512's config loading.

   Tests:
   - test_aux_head: zero-init output is 0 at step 0; probe mode produces no gradient on RSSM params; grad mode does; mask weights are 0 for the first 16 steps after `is_first`
   - test_nm512_adapter
   - test_leakage, all items in §6: the NaN-privileged-input identical-actions test, the deleted-head eval test, the encoder key allow-list, and PPO actor input dim 28

   CHECKPOINT.

5. Smoke runs on CPU via `pixi run python dreamer/nm512/dreamer.py`: `--configs hideseek dv3 debug_cpu` and `--configs hideseek ours debug_cpu` for both roles. Report wall time, grad steps/s, `aux_loss` and `aux_rmse_occ_m` from the logs.

   Then write `scripts/budget.py`. It takes a measured grad-steps/s and prints the GPU-hour table from AGENTS.md §10 / the team briefing.

6. Baseline and evaluator:
   - `baselines/ppo_lstm_asym.py`: CleanRL-style LSTM PPO; the actor sees obs28 and the critic sees obs28 + priv_state16. Run it for 20k steps as a smoke test.
   - `hideseek/eval/{evaluate,metrics}.py`: a batched evaluator with the fixed seed list, writing a JSON with every §8 metric for a random policy and for a debug Dreamer checkpoint.

   Final CHECKPOINT: give me a summary of what exists, test results, measured speeds, and every deviation from AGENTS.md with its reason.

Constraints:
- Do not add dependencies beyond those named in AGENTS.md §7.1 (as declared in `pixi.toml`) without asking. Any approved change edits `pixi.toml` and commits the regenerated `pixi.lock`.
- Do not touch vendored code outside the listed patch points.
- Never use the `log_` prefix for privileged data.
- Never feed `priv_*` keys to the encoder, the decoder, the actor or the bots.
- Keep all constants in `constants.py`.
- If a test reveals a spec problem (for example, a preset doorway too narrow for a 0.5 m agent), stop and tell me rather than changing the spec.
