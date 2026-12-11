# Proposed paper wording (2026-12-07 evening): completed evidence vs planned experiments

For the authors of `CMSC848X_Final_Project/main.tex` (the manuscript is not edited here). Items marked
**[planned]** must not be stated as results until their JSON exists. Numbers come from the files named in
`docs/CAMGAME_AUDIT.md`. Results from different game versions or environments go in separate tables.

## Abstract (replacement)

When a pursuer loses sight of an evader, it has to act on a guess of where the evader is now. We study this in a
two-player, finite-horizon, partially observable stochastic game: a Seeker and a Hider each act from their own 64 x 64
camera, own pose, the public clock and the known floor plan, and score zero-sum points for distinct tags. Each agent
learns with a DreamerV3-style world model whose recurrent latent is decoded into a categorical distribution over the
opponent's current cell, trained with cross-entropy against the true cell, which is privileged supervision only and
never reaches the policy. We ask two questions of the same models: can the world model infer and track the
opponent's location from observations and memory, and does giving the policy that predicted distribution improve
tagging or evasion? On held-out rounds, the Hider's belief locates the hidden Seeker better than camera-only and
even privileged last-sighting trackers 1-12 s after losing sight, and the Seeker's belief does so 1-12 s after
losing sight against the camera-only tracker; both beliefs are overconfident, and while the opponent is visible they
remain less precise than the camera allows. For gameplay, actors trained against a frozen world model learned to
exploit its reward errors, an effect we verify by replaying imagined action sequences in the simulator; we therefore
train a belief-reading actor and a uniform-grid actor with one shared world model that keeps learning from both.
**[planned]** Paired tags per round, belief vs uniform grid, with seeds and intervals.

## Problem formulation (new paragraph)

The game is a two-player, finite-horizon partially observable stochastic game. Its state comprises the map, both
agents' poses, the Hider's post-tag speed boost, the Seeker's freeze timer, the tag arming state and the remaining
round time; both agents act simultaneously and the next state depends on both actions. Each agent observes its own
camera image, its own pose, the public clock and the static floor plan, and keeps a recurrent memory. Tags give +1
to the Seeker and -1 to the Hider, so the scored objective is zero-sum; a Seeker exploration bonus, when used for
training, makes the training rewards general-sum, and evaluation always counts tags only. Dreamer is our approximate
learning method for this game: the recurrent latent summarises each agent's observation history, and the opponent
grid estimates one component of the hidden state; we do not claim it is a sufficient belief state, and training
against fixed scripted opponents makes no claim about equilibria.

## Method paragraph (replacement for the self-play and pillar descriptions)

The game is played on 49 training maps (a hand-made hallway map and 48 generated mazes) and evaluated also on 12
held-out maps; rounds last 90 s, the Seeker moves at 3.0 m/s and the Hider at 2.85 m/s, and after each tag the Seeker
is frozen for 5 s. The world model's encoder reads the camera image and the floor plan as one four-channel image and
the own pose and clock through an MLP; the recurrent state also receives the previous action. A belief head reads the
latent and outputs a distribution over 48 x 48 cells of 0.5 m of the walkable map, trained with gradient into the
latent. Each role's world model is first trained on 900 recorded rounds between scripted controllers. For the gameplay
question, within each role and training seed, a belief-reading actor and a control actor that reads a uniform
distribution over the map's walkable cells share one world model initialised from that tracker; the world model keeps
training on a fixed balanced mixture of scripted rounds and both actors' own rounds, and both actors are trained in
imagination against a fixed scripted opponent with identical settings. Both actors therefore read an
opponent-supervised latent, and their data jointly shape the shared model; the comparison measures the benefit of
explicit belief access under this protocol, not the value of a world model, and it is not a comparison with vanilla
Dreamer. The same final world model of each pair is used for that pair's tracking and gameplay evaluations.

## Results that can be stated now

- **Tracking (completed, current game; trackers; `docs/CAMGAME_AUDIT.md` 4.4).** Hider, after losing sight: 4.66 m
  mean-position error vs 5.85 m (camera-only last detection) and 5.47 m (privileged exact last sighting), better log
  score than the camera baseline, largest gain 1-12 s after the loss (3.77 vs 7.17 m at 3-6 s); similar on 12 unseen
  maps (5.38 vs 6.57 / 6.26 m). Seeker: better than the camera baseline 1-12 s after the loss (5.58 vs 7.20 m at
  3-6 s), worse in the first second (3.10 vs 1.92 m), about equal to the privileged baseline overall (6.27 vs 6.42 m).
  Both beliefs are overconfident once the opponent is out of view (90% regions hold the true cell 44-86% of the time).
  While the opponent is visible the belief is 2.0-2.6 m off, while a colour detector on the same image is 0.4-0.6 m
  off: the world model does not extract all the position information the camera provides.
- **Failure of frozen-model training (completed, development).** Fresh actors trained against a frozen world model
  collapsed in both input conditions and at two entropy settings; from matching full simulator states, the imagined
  ego-action sequences of such an actor predicted a tag in 56% of 126 starts and produced 0 tags when executed in the
  simulator (model exploitation).
- **Previous game version (separate table).** Self-play produced no Seeker that found the Hider (0.03 tags per round
  vs 2.75 for the scripted Seeker on the same starts) and no Hider measurably better than the scripted one; rising
  learner-vs-learner tag counts did not reflect improvement against fixed opponents.
- **[planned]** Gameplay comparison (paired tags, belief vs uniform grid, per role, with seeds and intervals),
  tracking of each pair's final shared world model, and the coverage-bonus decision (audit 9.2-9.3).
- **Do not claim:** that the grid is a sufficient belief state; that training finds an equilibrium; any gameplay
  benefit of the belief until the paired results exist; anything pooled with the vector-game study.

## Limitations paragraph (add)

Within a pair, the belief and control actors share one world model that both of their data update, so the comparison
is conditional on that coupling. Training seeds share the same pretrained tracker, so the intervals reflect variation
of the updated models and actors given that initialisation, not across independent tracker pretraining runs. The
world model treats rounds as never ending; the actor-critic cuts imagined returns at the round's end from the public
clock. Opponents are fixed scripted controllers; results against adaptive opponents are not tested.
