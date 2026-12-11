# DreamCatcher

**World-Model Opponent Prediction Under Visual Occlusion**
Kevin Eguida, Gavin Crisologo, Hyeontae Sung, Suhani Chaudhary — University of Maryland, CMSC 848X

A first-person camera-tag experiment: does learning to predict a hidden opponent help a Dreamer agent play?
The final game lasts **150 seconds at 5 Hz**, with 64×64 RGB observations, a known floor plan and the agent's own pose.
We compare an opponent-supervised world model with a belief-conditioned policy (GR) against a Dreamer baseline with
a latent not shaped by the opponent label, a diagnostic prediction probe and a uniform-grid policy input (VR). The opponent's true
position is a training label and evaluation reference, never a policy observation.

## Start here

- [Final paper](CMSC848X_Final_Project/main.pdf) and [LaTeX source](CMSC848X_Final_Project/main.tex).
- [Final release: models, recordings, results and videos](https://github.com/Kvnegd/CMSC848X_Final_Project/releases/tag/dreamcatcher-final-2026-12-11).
- [Reproduction guide](docs/DREAMCATCHER_REPRODUCE.md): from a CPU demo to reanalysis, evaluation and training.
- [Experiment protocol](docs/REDESIGN_PLAN.md), [implementation](docs/CAMGAME_METHOD.md), and [decision history](docs/CAMGAME_DECISIONS.md).
- [Browser game](web/arena/index.html): serve the checkout locally after restoring `browser-agents.tar`.
- [Geometric prediction follow-up](docs/FILTER_BELIEF_PLAN.md): implemented filter and completed pretraining pilots; **not** the policies evaluated in the paper.

## Main result and its limits

Across three policy training seeds, the learned Hider conceded 7.50 versus 8.28 tags per 150-second round on held-out
maps (paired difference −0.79, 95% interval [−1.37, −0.01]). The Seeker comparison was inconclusive: 2.41 versus 2.65
(difference −0.24, [−0.65, 0.22]). The scripted reference scores 5.35 against itself. These are comparisons against
fixed scripted opponents, not adaptive self-play. Within a role and method, policy seeds share a pretrained world model.
See the paper for tracking metrics, uncertainty and limitations; result JSONs are included in `results.tar`.

## Quick CPU demo (no trained weights needed)

Install [Pixi](https://pixi.sh), then from the repository root:

```bash
pixi install --locked
pixi run python scripts/camgame/play_round.py --seeker scripted_medium --hider scripted_medium \
  --seed 30500 --map G20o10 --device cpu --out runs/demo/round_30500.npz
pixi run python scripts/camgame/make_clip.py --chase runs/demo/round_30500.npz --start 0 --stop 149 \
  --out runs/demo/scripted.mp4
```

The demo is a real simulator recording. A full round takes 750 steps; a 150-frame crop is 30 seconds at 5 Hz.
The legacy `make_clip.py` is an inspection renderer with per-frame heatmap scaling; the presentation renderer uses
one fixed probability scale and preserves the acting policy's saved recurrent beliefs.

## Setup and tests

```bash
pixi run check-torch
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pixi run test
```

CPU inference and simulation work without a GPU. Full training was performed on RTX A6000/A5000 GPUs and requires
substantial time and memory. Run one job at a time on a shared workstation; the guide keeps full training opt-in.
The lockfile defines Python 3.10 and the dependencies. Linux is the verified training platform; other lockfile
platforms are not a claim of tested training portability. LaTeX needs a separate TeX installation.

## Repository map

| Location | Purpose |
|---|---|
| `hideseek/camgame/` | Final camera game, rendering, map geometry, scripted controllers and data recording |
| `dreamer/camgame_*.py` | World models, policies, belief head/filter and checkpoint provenance |
| `scripts/camgame/` | Recording, training, evaluation, analysis and figure/video commands |
| `scripts/release/` | Checksummed artifact packaging and safe restoration |
| `configs/` | Fixed maps, names and experiment settings |
| `tests/` | Dynamics, observation leakage, agent, filter and provenance checks |
| `CMSC848X_Final_Project/` | Final paper, bibliography and figures |
| `web/arena/` | Browser implementation; model weights are release assets |
| `runs/` | Restored evidence and models (not tracked in Git) |

The historical vector-observation game (`hideseek/env`, legacy training scripts) remains for attribution and old
experiment reproduction. Its rules in `AGENTS.md` are **not** the final camera game's rules. The older `CAMGAME.md`
and audit logs retain earlier experiments; use this README, the reproduction guide and `REDESIGN_PLAN.md` for the final run.
No research evidence or shared-repository history was deleted during submission cleanup.

## Attribution and access

The project builds on NM512's DreamerV3 implementation; its [MIT license](dreamer/nm512/LICENSE) and
[modification record](dreamer/nm512/PATCHES.md) are retained. The paper credits related work and all project authors.
This personal submission repository is separate from the team's shared repository. If it is private, your professor
needs an invitation; GitHub has no link-only/unlisted repository mode. Release assets inherit repository access.
