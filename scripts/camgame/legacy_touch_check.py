"""Legacy env-v3 motivation check (pixi run python scripts/camgame/legacy_touch_check.py).

Reproduce the prompt's legacy scripted claim: medium SeekerBot vs medium HiderBot, run_matchup on
eval_episodes(100, seed0=20_000). Count first physical touch (= tag 1; the legacy core can only touch
during pursuit with cooldown 0, which is always true before tag 1) and whether a Seeker visibility-loss
onset happened strictly before that touch. Legacy env-v3 rules, scripted controllers only."""
import collections
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.eval.evaluate import eval_episodes, make_policy, run_matchup

eps = eval_episodes(100, seed0=20_000)
recs = run_matchup(make_policy("scripted_medium", 0), make_policy("scripted_medium", 1), eps, n_envs=32)
touched = [r for r in recs if r.tag1_t is not None]
onset_before = [r for r in touched if any(t < r.tag1_t for t in r.onset_t["seeker"])]
per = collections.Counter(r.preset for r in touched)
out = {
    "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "episodes": len(recs),
    "first_touch": len(touched),
    "seeker_onset_before_touch": len(onset_before),
    "first_touch_by_preset": dict(sorted(per.items())),
    "tag2": sum(r.tag2_t is not None for r in recs),
}
out_path = ROOT / "runs/camgame/legacy/legacy_touch_check.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
