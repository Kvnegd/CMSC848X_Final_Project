"""Stage 2: alternating frozen-opponent self-play (AGENTS.md §9).

* :mod:`hideseek.selfplay.frozen_opponent`: a frozen Dreamer checkpoint as an opponent policy.
* :mod:`hideseek.selfplay.opponent_pool`: ``ckpt:<path>`` / ``pool:<dir>`` opponent specs and the
  per-episode 50/30/20 mixture.
* ``scripts/lab/run_stage2_chain.sh``: the phase loop.

Nothing here changes ``hideseek/env``; opponents plug into ``SingleAgentEnv`` as factories.
"""
