# DreamCatcher method: formulation, information flow, losses, evaluations, and relation to the vector-game study

**Premise.** Can a world model infer and track an opponent's location from first-person observations and memory,
and does giving its predicted location distribution to the policy improve tagging and evasion? Both questions are
answered with one method and, within each (role, training seed), one world model: (A) tracking evaluation of its
filtered belief, (B) policy evaluation of a belief-reading actor against a matched uniform-grid actor that shares
that world model. Code: `dreamer/camgame_agent.py`, `scripts/camgame/train_matched.py`. Protocol changes are dated
in `docs/CAMGAME_AUDIT.md` (sections 8-9).

## 0. Formulation: a two-player, finite-horizon partially observable stochastic game (POSG)

- **State** `s_t`: the map (floor plan), both agents' positions and headings, movement state (the Hider's post-tag
  speed boost), the Seeker's translation-freeze timer, the tag arming state, the score and the remaining round time
  (450 steps of 0.2 s).
- **Actions:** each agent chooses one of 27 actions (9 egocentric moves x 3 turns) at every step; the next state
  depends on both actions (simultaneous moves).
- **Observations** (per agent, partial): its own 64 x 64 camera image, its own position and heading, the public clock
  (time left, Seeker freeze left) and the known floor plan. The opponent is seen only through pixels.
- **Rewards:** the scored objective is zero-sum: +1 to the Seeker and -1 to the Hider per distinct tag. A Seeker
  exploration bonus (section 3) makes the *training* rewards general-sum; evaluation always uses tags only.
- **Horizon:** finite (the round ends at the clock's end).

**Learning approach.** Each agent's policy is learned with a DreamerV3-style world model: a recurrent latent state
summarises its observation and action history, and an actor-critic is trained in imagined rollouts of that model.
The opponent-location grid is a learned estimate of one component of the hidden state (the opponent's current
position); it is not a complete or sufficient belief state over the game state. Opponents during training are fixed
scripted controllers, so nothing here searches for an equilibrium; self-play is deferred and makes no equilibrium
claim either.

## 1. Information available to the agent

| Input to the observation encoder / RSSM / actor | Source |
|---|---|
| First-person RGB image, 64 x 64 | `obs["image"]` (CNN) |
| Static floor plan of the round's map, 64 x 64, 1 channel (public) | `obs["map"]` (CNN, stacked with the image as a 4th channel) |
| Own position and heading: (x/12, y/12, sin, cos) | `obs["pose"]` (MLP) |
| Public clock: time left, Seeker freeze left | `obs["clock"]` (MLP) |
| Previous own action | RSSM input |
| Recurrent memory of all of the above | RSSM state `h_t` |

Verified on the constructed encoder (printed at every run start and pinned by `test_encoder_reads_only_public_keys`):
`Encoder CNN shapes: {'image': (64, 64, 3), 'map': (64, 64, 1)}`, `Encoder MLP shapes: {'clock': (2,), 'pose': (4,)}`.

The opponent's true position, velocity and chosen action never enter the encoder, the RSSM, the actor or the critic.
**Privileged training supervision:** the opponent's true cell (`priv_opp_cell`, from the simulator, stored in replay)
is the cross-entropy target of the belief head in world-model updates; it is also the reference for evaluation. The
simulator's tags are the reward. `priv_in_view` is stored but used by no loss. Checks:
- the encoder's keys are an explicit allow-list and an NM512 patch asserts no `priv_` key is selected;
- beliefs and actions are identical with real, NaN, shuffled or deleted hidden labels at inference
  (`test_hidden_labels_do_not_change_beliefs_or_actions`);
- actor-critic updates are identical with altered or NaN hidden labels in the replay batch
  (`test_actor_training_never_reads_privileged_keys`); imagination starts are posterior states computed from public
  inputs only;
- evaluation and opponents act on their own public observations (`tests/test_camgame_eval_provenance.py`).

When the opponent is visible, the belief is whatever the belief head infers from the latent; it is never overwritten
with the simulator's position.

## 2. Architecture as implemented

```
image (64x64x3) + floor plan (64x64x1) --CNN (4 conv, 32-256 ch)--+
own pose (4) + clock (2) -------------------------MLP (2 x 256)---+--> embedding e_t
                                                                         |
h_{t-1}, z_{t-1}, a_{t-1} --GRU (512)--> h_t --posterior q(z_t | h_t, e_t)--> z_t  (32 x 32 categorical)
                                         s_t = [h_t, z_t]  (1,536 features)
     decoders (image, pose, clock) | reward head | continuation head | belief head (MLP 2 x 512 -> 2,304 logits,
                                                                        48 x 48 cells of 0.5 m, non-walkable masked)
                                                                         | b_t = softmax(masked logits)
actor:  MLP(2 x 512) over [ s_t , GridEncoder(g_t) ]   g_t = b_t (belief actor) or uniform over walkable cells (control)
critic: MLP over s_t only
```

- **Memory** is carried only by the RSSM state. The previous belief grid is not fed back; the belief at each step is
  a fresh read-out of the current latent.
- **The known map** is used three ways: as the fourth CNN input channel at every step (so the latent, the belief and
  the actor see the floor plan); as the walkable mask on the belief logits (training and inference); and in the
  actor's grid input: the control's uniform grid is the walkable mask normalised, and the grid encoder also receives
  the number of walkable cells. The control actor therefore sees the map's shape explicitly; only the opponent
  information differs between the two actors.
- **The belief head trains the latent** (`belief_grad: True`): both actors read an opponent-supervised latent.
  Actor gradients never reach the world model or the belief head.

## 3. Training (current protocol)

| Stage | What is trained | Data |
|---|---|---|
| Tracker (per role) | world model incl. belief head: image MSE, pose and clock symlog-MSE, reward two-hot, continuation BCE (`is_terminal` = 0 everywhere), KL balancing (0.5 / 0.1, free nats 1.0), belief cross-entropy vs the true cell (weight 1.0; the first 8 steps of a mid-round chunk not scored); 12,000 updates | 900 recorded rounds of scripted Seeker vs scripted Hider (`chases/v6/train`) |
| Matched training (per role and training seed; `train_matched.py`) | one world model, initialised from the role's tracker and **updated** with the same losses, shared by a belief actor and a control actor that start from identical weights; each actor-critic trained in imagination | each cycle 16 rounds vs the fixed scripted opponent (8 per actor, same seeds); world-model batches: 1/2 a fixed store of 200 scripted rounds, 1/4 each actor's own rounds; actor batches: 1/2 own rounds, 1/2 the store |

Actor-critic recipe (`recipe_v2` + `ent_1e3`): REINFORCE on lambda-returns in imagination (horizon 15, discount 0.99,
lambda 0.95), entropy bonus 1e-3; returns cut at the scored round's end from each start's public clock;
imagination starts with a memoryless latent (first 8 steps of a mid-round chunk) left out; uniform per-step replay
coverage. Updates per cycle: 113 world-model updates on pooled data and 113 actor-critic updates per actor.

**Imagination** starts from posterior states of replayed chunks and rolls the RSSM prior forward under the actor's
own (ego) actions. At every imagined state the reward head gives the predicted tag reward and the belief head a
predicted belief, which the belief actor reads; this is an open-loop prediction without new observations, distinct
from the filtered belief during play. The opponent's behaviour is not modelled explicitly (no opponent-action model,
no search over opponent actions); its motion is only implicit in the learned dynamics.

**Seeker coverage bonus (development comparison, audit 9.2-9.3).** Training reward `r_t = r_tag,t + b_t`,
`b_t = 0.01 * 1[c(p_t) not in V_{t-1}] * 1[credited < 50]` (2 m cells, visitation `V` reset each round, at most 0.5
per round). In imagination `V` comes from the replayed round's own positions up to the start, and the imagined own
positions are computed exactly from the start pose, the public floor plan, the public freeze timer and the imagined
ego actions with the game's own movement rules (`hideseek/camgame/kinematics.py`). The reward head stays tag-only.

## 4. The two evaluations (same world model within a pair)

- **A. Tracking:** the filtered belief from the role's own observations on fixed held-out recorded rounds
  (`chases/v6/heldout`: training maps, `heldout_unseen`: 12 unseen maps), by history type (visible, never seen, seen
  then lost, time since sighting); error of the expected position, log score of the true cell, 90%-region hit rate
  and area. Baselines on identical steps: uniform over walkable cells; camera-only last detection (non-privileged);
  exact last sighting (privileged, optimistic). Done for the trackers (audit 4.4); for the matched runs, on each
  pair's final shared world model.
- **B. Policy:** the pair's belief and control actors, each trained under its own input condition, evaluated with the
  pair's final shared world model on identical starts against the fixed scripted opponent (training maps primary,
  held-out maps secondary; greedy actions primary, sampled secondary). Primary score: tags (Seeker: made; Hider:
  conceded). Paired analysis: `hideseek/camgame/arm_analysis.py`.
- **Claim this supports:** the benefit of explicit belief access *under this shared-model training protocol*: both
  actors read an opponent-supervised latent and their data jointly shape the shared world model. It is not a
  comparison with vanilla Dreamer or with an agent without a world model. Intervals resample training seeds and
  paired starts; seeds share the same pretrained tracker initialisation, so they reflect variation of the updated
  models and actors given that initialisation, not independent tracker pretraining runs.

## 5. Relation to the vector-game study (Gavin's; preserved, reported separately)

Both studies share the NM512 DreamerV3 backbone (RSSM with a 512-unit GRU and 32 x 32 categorical latent,
imagination actor-critic) and supervise an opponent head on the latent with the opponent's true position from
replay. Everything else differs, so **scores are never pooled across the two environments**:

| | Vector game (`env-v3`, `AGENTS.md`) | Camera game (this study) |
|---|---|---|
| Observation | 28-d vector: 16 lidar rays, own pose and velocity, opponent relative position *when visible* (cone + ring + line of sight), visibility flag, prep timer, injury, cooldown | 64 x 64 first-person RGB image, floor plan, own pose, clock |
| Arena | 15 x 15 m, 4 presets | 49 training maps (hallway map + 48 generated mazes), 12 held out |
| Opponent head | 2-D position regression (MSE, occlusion-weighted, beta 5), gradient or probe mode | categorical belief over 2,304 cells of the floor plan (cross-entropy) |
| Policy input | latent only (the head is never read by the actor) | latent + an explicit grid (belief, or the uniform control) |
| Reward | +3 tag 1, +10 tag 2 (terminal), +-0.02 per step for visibility | +-1 per distinct tag (Seeker training may add the coverage bonus); 90 s rounds, no terminal state |
| Training | Stage 1 vs randomized scripted bots (500k env steps), Stage 2 alternating frozen-opponent self-play | tracker on 900 scripted rounds, then matched actors with a shared updated world model against fixed scripted opponents |
| Compared methods | recurrent PPO with privileged critic, vanilla DreamerV3 (probe), DreamerV3 + opponent head (grad) | belief-reading actor vs uniform-grid actor on a shared world model |

Gavin's run outputs are not on this machine (`runs/` is not in git); his results stay in his own tables.
