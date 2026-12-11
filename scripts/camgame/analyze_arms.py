"""Matched-arm analysis (docs/CAMGAME.md "Analysis plan"): paired belief-minus-prior differences.

Reads every evaluation JSON under ``--dir`` (recursively) written by ``scripts/camgame/evaluate.py`` (schema 2,
with recorded provenance), takes each file's condition from its metadata (role, arm, training seed, frozen
world model, opponent, map split and pool, game settings), pairs belief and prior by training seed and
evaluation-round seed, and writes ``analysis.json`` (coverage + results) and ``tab_arms.tex`` next to them.
The pairing, bootstrap and verdict rules are in ``hideseek/camgame/arm_analysis.py``. Files without provenance
(schema 1) are refused, not guessed.

Primary comparisons: training map pool (``--maps train``) against the common opponents (the other role's final
self-play snapshot and ``scripted_medium``). Held-out maps are reported separately.

    pixi run python scripts/camgame/analyze_arms.py --dir runs/camgame/eval/arms_v2
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame.arm_analysis import AnalysisError, analyse, row_from_eval, table_rows  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = ROOT / a.dir
    rows, skipped = [], []
    for p in sorted(d.rglob("*.json")):
        if p.name in ("analysis.json",):
            continue
        ev = json.loads(p.read_text())
        if "per_round" not in ev:
            continue
        try:
            rows.append(row_from_eval(ev, str(p.relative_to(ROOT))))
        except AnalysisError as e:
            skipped.append(str(e))
    res = analyse(rows, n_boot=a.n_boot, seed=a.seed)
    res["skipped_files"] = skipped
    res["plan"] = "docs/CAMGAME.md, Analysis plan (2026-12-06, amended 2026-12-07); paired rules: hideseek/camgame/arm_analysis.py"
    (d / "analysis.json").write_text(json.dumps(res, indent=1))
    lines = [r"\begin{tabular}{lllcrcl}", r"\toprule",
             r"Role & opponent & maps & seeds & belief $-$ prior & 95\% CI & verdict \\", r"\midrule"]
    for r in table_rows(res):
        if r["difference"] is None:
            lines.append(f"{r['role']} & {r['opponent']} & {r['maps']} & 0 & -- & -- & {r['status']} \\\\")
        else:
            lines.append(f"{r['role']} & {r['opponent'].replace('_', ' ')} & {r['maps']} & {r['seeds']} & {r['difference']:+.2f} & "
                         f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] & {r['verdict']}{'' if r['status'] == 'complete' else ' (partial)'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (d / "tab_arms.tex").write_text("\n".join(lines) + "\n")
    for key, cov in res["coverage"].items():
        print("coverage", key, json.dumps(cov))
    for r in table_rows(res):
        print(json.dumps(r))
    for s in skipped:
        print("skipped:", s, file=sys.stderr)


if __name__ == "__main__":
    main()
