# Reproduce the final DreamCatcher experiment

Canonical submission: **[Kvnegd/CMSC848X_Final_Project](https://github.com/Kvnegd/CMSC848X_Final_Project), `main`**.
Versioned release: **`dreamcatcher-final-2026-12-11`**. The paper is `CMSC848X_Final_Project/main.pdf`.
This guide describes the 150-second redesign, not the earlier 90-second experiment retained in the historical logs.

## 1. Checkout and environment

```bash
git clone https://github.com/Kvnegd/CMSC848X_Final_Project.git
cd CMSC848X_Final_Project
git checkout dreamcatcher-final-2026-12-11
pixi install --locked
pixi run check-torch
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pixi run test
```

Private repository access requires an invitation and authenticated GitHub access. No repository tokens belong in
source files. Pixi manages Python 3.10, NumPy, PyTorch and the plotting/video dependencies. Use a CUDA-capable Linux
machine for full training. Simulation, inference, tests and result reanalysis can run on CPU; CPU inference is slower.
Do not launch the historical multi-GPU scheduler simply to inspect results.

## 2. Restore only the artifacts you need

Download `SHA256SUMS` and selected archives from the release into `downloads/`. With the optional GitHub CLI:

```bash
gh release download dreamcatcher-final-2026-12-11 --repo Kvnegd/CMSC848X_Final_Project \
  --dir downloads --pattern SHA256SUMS --pattern manifest.json --pattern results.tar
pixi run python scripts/release/unpack.py downloads
```

Or download the same files using the release's web page. The unpacker verifies SHA-256, rejects unsafe paths and
refuses to overwrite different existing files. Run it in a fresh checkout, not one with a `runs` symlink pointing
outside the checkout. It is safe to rerun with identical files. Add more archives to `downloads/` and rerun as needed.
`manifest.json` records individual file hashes, sizes and paths as well as archive hashes. Archives use repository-relative
paths, so the released commands and checkpoint provenance can locate their inputs. Original run metadata retains
historical training commits and machine paths; these are evidence, not installation requirements.

| Asset | Contents | Use |
|---|---|---|
| `results.tar` | Evaluation and diagnostic JSONs, learning curves, training metadata and metrics | Check all paper numbers without inference |
| `recordings.tar` | 1,800 training rounds, 100 development rounds on training maps, 100 held-out-map rounds, original manifests | Retraining, tracking diagnostics, figures |
| `world-models.tar` | GR and VR 18k pretrained models for both roles; FR pilot models; metadata | Figures, initialization, follow-up inspection |
| `policies-GR-hider.tar`, `policies-GR-seeker.tar` | Our cycle-120 belief policies, seeds 0, 1, 2 | Gameplay evaluation and inference |
| `policies-VR-hider.tar`, `policies-VR-seeker.tar` | Baseline cycle-120 prior policies, seeds 0, 1, 2 | Matched baseline evaluation |
| `browser-agents.tar` | Browser weights and parity references | Interactive browser game |
| `presentation.tar` | Two silent slide videos, web encodings, posters, captions and source recordings | Presentation and website |

The complete artifact set is about 6 GB. Checkpoint archives retain original checkpoints rather than converting or
retraining them. Intermediate checkpoints, optimizer replay snapshots and temporary caches are not included: the
release supports final evaluation and training from scratch, not bitwise continuation of an interrupted historical job.
All learning-curve measurements are included; rerunning a curve's intermediate checkpoint requires retraining it.

## 3. Recompute reported comparisons (CPU)

Restore `results.tar`, then:

```bash
pixi run python scripts/camgame/analyze_2x2.py --role hider \
  --ours runs/camgame/eval/matched_GR_c120 --vanilla runs/camgame/eval/matched_VR_c120 \
  --require-seeds 0 1 2 --require-cells ours/belief vanilla/prior --expect-rounds 200 --out runs/reproduction/hider.json
pixi run python scripts/camgame/analyze_2x2.py --role seeker \
  --ours runs/camgame/eval/matched_GR_c120 --vanilla runs/camgame/eval/matched_VR_c120 \
  --require-seeds 0 1 2 --require-cells ours/belief vanilla/prior --expect-rounds 200 --out runs/reproduction/seeker.json
```

The paper's comments identify the JSON behind each number. Tracking before policy training is in
`diagnosis/stage_r1/{GR,VR}_<role>_ckpt_18000.json`; tracking during policy training is in
`diagnosis/stage_r1_phase2/`; held-out-map tracking is in `diagnosis/matched_{GR,VR}_c120/`.
Do not conflate the 50-round development tracking analysis with 200-round policy tests or the earlier factorial experiment.

## 4. Play a learned policy and render its actual beliefs

Restore `policies-GR-hider.tar`. This requires no training data:

```bash
pixi run python scripts/camgame/play_round.py --seeker scripted_medium \
  --hider agent:runs/camgame/matched_GR/hider/s0/belief/c120.pt \
  --seed 30500 --map G20o10 --device cpu --out runs/demo/round_30500.npz
pixi run python scripts/camgame/make_clip.py --chase runs/demo/round_30500.npz --beliefs-from-file \
  --start 64 --stop 213 --out runs/demo/belief.mp4
```

`agent:` takes greedy actions; `agent_sample:` samples actions. Both retain recurrent history from reset. Beliefs are
saved at observation `t`, before action `t+1`, and come from the acting checkpoint. The final record row repeats the
previous belief and should not be used as an independent prediction. The example crop avoids that row.

For the polished fixed-scale videos restore `presentation.tar` and use its existing MP4s, or run
`pixi run python scripts/camgame/presentation_videos.py` from the repository root. The script records missing full
episodes before cropping, selects by visibility rather than prediction error, and uses CPU inference sequentially.

## 5. Evaluate the final checkpoints

Example, full 200-round Hider test on held-out maps:

```bash
pixi run python scripts/camgame/evaluate.py --seeker scripted_medium \
  --hider agent:runs/camgame/matched_GR/hider/s0/belief/c120.pt \
  --rounds 200 --envs 20 --workers 6 --maps heldout --out runs/reproduction/hider_s0_heldout.json
```

Repeat for both roles, seeds 0–2, GR/belief and VR/prior, training/held-out maps, and greedy/sampled actions.
For the Seeker put the checkpoint on `--seeker` and `scripted_medium` on `--hider`. The historical recipe is
`scripts/camgame/run_jobs.py:eval_commands`; checkpoint role, configuration and actor input are validated by
`dreamer/camgame_provenance.py`. The published results use these batch settings; changing batch size can change the
order of stochastic latent draws. Exact floating-point trajectories are not guaranteed across hardware.
For a small CPU check, use `--device cpu --rounds 2 --envs 1 --workers 1`; do not compare that smoke test to the paper.

## 6. Rebuild the paper and figures

The committed figures suffice to compile the paper. Install a standard TeX distribution with `latexmk`, pdfLaTeX,
BibTeX, IEEEtran, Times, natbib, hyperref and booktabs, then:

```bash
latexmk -pdf -cd -interaction=nonstopmode -halt-on-error CMSC848X_Final_Project/main.tex
```

To regenerate figures restore `results.tar`, `recordings.tar` and `world-models.tar`:

```bash
pixi run python scripts/camgame/paper_figures_r1.py arenas
pixi run python scripts/camgame/paper_figures_r1.py wm_curves
pixi run python scripts/camgame/paper_figures_r1.py belief_seq
pixi run python scripts/camgame/paper_figures_r1.py policy_curves
pixi run python scripts/camgame/paper_figures_r1.py tab_behaviour
pixi run python scripts/camgame/paper_figures.py tab_r1 \
  --seeker60 runs/camgame/eval/analysis_r1_seeker_c60.json --hider60 runs/camgame/eval/analysis_r1_hider_c60.json \
  --seeker120 runs/camgame/eval/analysis_r1_seeker_c120.json --hider120 runs/camgame/eval/analysis_r1_hider_c120.json \
  --scripted runs/camgame/eval/scripted_ref_r1 --out CMSC848X_Final_Project/figures/tab_r1.tex
pixi run python scripts/camgame/paper_figures.py tab_2x2 \
  --seeker runs/camgame/eval/analysis_2x2_seeker_c30.json --hider runs/camgame/eval/analysis_2x2_hider_c30.json \
  --scripted runs/camgame/eval/scripted_ref_iter1 --out CMSC848X_Final_Project/figures/tab_2x2_c30.tex
pixi run python scripts/camgame/paper_figures.py tab_2x2 \
  --seeker runs/camgame/eval/analysis_2x2_seeker_c60.json --scripted runs/camgame/eval/scripted_ref_iter1 --out CMSC848X_Final_Project/figures/tab_2x2_seeker_c60.tex
pixi run python scripts/camgame/arch_figure_assets.py
pixi run python scripts/camgame/arch_figure_r1.py  # requires Google Chrome for the SVG/PDF export
```

Each generated figure has a `.sources.json` file. Rendering can vary slightly with fonts and plotting versions.
The browser game is served with `pixi run python -m http.server 8000`, then open
`http://localhost:8000/web/arena/`. Its exported seed-2 policies were selected on training-map tests, not held-out maps.

## 7. Retrain from scratch (optional, expensive)

Restore `recordings.tar`, or regenerate it with one worker to limit memory:

```bash
pixi run python scripts/camgame/record_chases.py --split train --rounds 900 --workers 1 --out runs/reproduction/data
cp runs/reproduction/data/manifest_train.json runs/reproduction/data/manifest_train_first900.json
pixi run python scripts/camgame/record_chases.py --split train --rounds 900 --seed-offset 900 --mix sighting --workers 1 --out runs/reproduction/data
pixi run python scripts/camgame/record_chases.py --split heldout --rounds 100 --workers 1 --out runs/reproduction/data
pixi run python scripts/camgame/record_chases.py --split heldout_unseen --rounds 100 --workers 1 --out runs/reproduction/data
```

The second training batch leaves both sets of files but replaces `manifest_train.json`; retain the first manifest
under a separate name if regenerating. The release preserves the original combined manifest. Data generation uses
fixed split seeds and the final 750-step environment; no test outcomes determine admission.

Example GR Hider training (repeat for both roles and the baseline):

```bash
pixi run python scripts/camgame/train_tracker.py --role hider --data runs/camgame/chases/r1 \
  --updates 18000 --eval-every 6000 --eval-rounds 100 --no-unseen-eval --seed 0 \
  --configs camgame exposure --logdir runs/reproduction/tracker_GR/hider_s0
pixi run python scripts/camgame/train_matched.py --role hider --seed 0 --cycles 120 \
  --wm runs/reproduction/tracker_GR/hider_s0/ckpt_18000.pt --opponents scripted_medium \
  --configs camgame recipe_v3 ent_1e3 hider_exposure_r --arms belief \
  --envs 8 --updates-per-cycle 188 --workers 1 --preload runs/camgame/chases/r1 --preload-rounds 200 \
  --dev-data runs/camgame/chases/r1 --save-every 5 --logdir runs/reproduction/matched_GR/hider/s0
```

VR pretraining adds `probe_belief` to `camgame exposure`; its policy uses `--arms prior` and adds `probe_belief`
to the role's policy configuration. For Seekers replace `hider_exposure_r` by `cov_bonus exposure`. Train policies
with seeds 0, 1 and 2 from the same role/family pretrained model. The original run metadata in `results.tar` is the
authoritative argument record. Historical runs extended 30→60→120 cycles; direct 120-cycle training uses the same
schedule but is not a claim of bitwise identity. The original multi-machine scheduler is retained for provenance,
not required for these standalone commands. Never train into the released evidence directories.

The FR geometry filter is follow-up work: both seed-0 pretraining pilots reached 18k updates, but no FR policy
comparison is reported. Its plan, assumptions and limitations are in `FILTER_BELIEF_PLAN.md`.

## Source provenance

This standalone submission imports the final DreamCatcher redesign source at
`a79719de7cd7401cae11b39874e06f187324dd69`. Its Git history starts with that source snapshot.
Run records retain the original experiment commit IDs, which refer to the source repository at the time of training.
The tracked paper and release PDF were rebuilt with the standalone repository link. The archived results, models and
recordings retain their original hashes.
