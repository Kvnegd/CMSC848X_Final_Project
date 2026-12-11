# Redesign plan review log

Host: Claude Code (coordinator). Reviewer: Codex (read-only). Plan: docs/REDESIGN_PLAN.md. Max rounds: 2. Scope: plan review only (no build authorized).

## Round 1 (Codex, gpt-6.2-sol, high effort, read-only; result /tmp/claude-1002/s/384434691547/scratchpad/claudex/round1/claudex-pp11hlov/result.json)

Verdict: REVISE. 13 findings (RD-01..RD-13: 5 high, 6 medium, 2 low); full text in the result file.

Dispositions (host):
- RD-01 accepted: redesign isolated on branch `redesign` in its own checkout; iteration 1 runs only from fix/trustworthy-comparison; launch and analysis guards (RD-05, RD-07).
- RD-02 accepted: scripts/camgame/validate_chases.py (seed ranges, planned mix per seed, 751 steps, map pools); combined manifest; store = seeds 40000-40199.
- RD-03 accepted: jobs.py init-redesign (GR/VR, r1 data, 188 updates, recipe_v3, separate outputs); run_jobs uses the job's data for store, exposure check and diagnostics.
- RD-04 accepted: strict --resume (checkpoints and both replays required unless --allow-empty-replay), store and torch RNG saved/restored, atomic replay snapshots; tiny-model test passed.
- RD-05 accepted: analyze_2x2 refuses pairs with different rules, map pool, opponent or checkpoint; --require-seeds for final.
- RD-06 accepted: --eval-every 6000 --no-unseen-eval; diagnose_world_model on r1/heldout at 6k/12k/18k.
- RD-07 accepted: train_matched checks the world model's role and belief_grad against the run; fresh tracker directories.
- RD-08 accepted (Kevin approved): recipe_v3 masks actor loss and entropy at or after the buzzer; test.
- RD-09 accepted: tie-aware AUC shared with the diagnostic; test.
- RD-10 decided by Kevin: 0.0012 per visible step (hider_exposure_r), bound 0.9 per 150 s round.
- RD-11 not adopted: team-internal transfer with the tarball sha256 published separately; recorded as a limitation.
- RD-12 accepted: update totals stated (5,452 at 30 cycles, 11,092 at 60).
- RD-13 accepted: eye hidden from a human Hider unless the opponent is revealed; parity claim narrowed.

## Round 2 (Codex, resumed session; result /tmp/claude-1002/s/384434691547/scratchpad/claudex/round2/claudex-axvrc80d/result.json)

Verdict: REVISE (round cap of 2 reached). Plan-level decisions accepted by the reviewer (reward coefficient, terminal
mask, AUC, browser); 10 implementation defects: RD-01 shared scheduler state across checkouts (high), RD-02 validator
coverage (high), RD-03 redesign transfer (medium), RD-04 resume generations and RNG ordering (high), RD-05A analyzer
condition per split (high), RD-05B analyzer completeness (medium), RD-07 checkpoint digest at launch (medium), RD-14
final tests only at final budgets (medium), RD-15 near-miss alignment (low), RD-16 blocked dependents (medium).
Host position: all ten are valid code defects; fixing them before any redesign launch (none had run). Not approved;
re-review requires Kevin's decision on another round.
Round-2 fixes (host, commit below): RD-01 per-experiment scheduler directory and identity check (DC_JOBS_DIR=runs/camgame/jobs_r1,
DC_EXPERIMENT=redesign_r1); RD-02 validator checks manifest rules, manifest-file mapping, held-out controllers, array shapes
and freeze; RD-04 RNG restored after the exposure check, missing/wrong-cycle RNG refused, extension retries roll back to
the c30 snapshot; RD-05A/B conditions checked per split and mode, full game config and checkpoint across groups, duplicate
round seeds refused, --require-cells; RD-07 world-model sha256 verified at launch; RD-14 test suite only at final budgets;
RD-15 near-miss uses the pre-step armed flag; RD-16 dependents of failed jobs blocked and terminal. RD-03 (redesign
transfer bundle) deferred until redesign jobs are assigned to the A6000s. Not re-reviewed (round cap).

## Round 3 (Codex, resumed session; result /tmp/claude-1002/s/384434691547/scratchpad/claudex/round3/)

Verdict: REVISE: 8 findings (RD-01B, RD-02, RD-03, RD-04, RD-05B, RD-07, RD-17, RD-18). Kevin asked for this third round;
host fixes (next commit): single launcher scripts/camgame/redesign.sh and a rules guard in jobs.load (RD-01B); validator
covers every array training reads, binds manifest rows to seeds and records per-file digests, and training consumes the
validated inventory (hideseek/camgame/inventory.py) (RD-02); redesign transfer built from the manifest (make_bundle_r1.sh,
setup_remote_r1.sh) (RD-03); per-cycle snapshot generations with a digest record published last, resume reads that
generation, the c30 verifier requires it (RD-04); analyzer requires the expected round count and the same map per round
seed (RD-05B; the checkpoint cycle is taken from the c<cycle>.pt name, residual: not cross-checked against the embedded
cycle); world-model jobs verify updates, role, supervision mode and data, and policy jobs launch only with the verified
digest of their world model (RD-07); manifest writes under an exclusive lock and status is read-only (RD-17); atomic
evaluation and diagnosis JSON, failures counted and skipped after two tries (RD-18). Kevin chose to stop the review
loop here; these fixes are not re-reviewed.
