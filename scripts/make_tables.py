"""Report tables from evaluation JSONs (AGENTS.md §8, §11: numbers only from eval/*.json).

Reads only ``<runs>/**/eval/*.json`` files written by ``hideseek.eval.evaluate`` and
``hideseek.eval.crossplay``. Nothing comes from TensorBoard or training logs.

Evaluation JSONs are grouped by (method, agent role, opponent, checkpoint name, action mode). The
method, role and seed come from the ``run_meta`` the evaluator embedded for the learned checkpoint;
if it is missing they are read from the path ``.../<method>/<role>/s<seed>/eval/<ckpt>.json``.
Each cell is the mean across seeds with a 95% percentile-bootstrap CI (``metrics.bootstrap_ci``,
fixed RNG); ``n`` is the number of seeds. With one seed the value is shown without a CI. If one seed
has several JSONs for the same key, the newest file wins and a note is printed.

Tables (Markdown; ``--csv`` also writes every cell as one long CSV):
  1. task + occlusion metrics          4. analysis metrics (intercept vs trail, Hider behaviour)
  2. opponent-head probe (RMSE, m)      5. per-preset capture rate
  3. imagination RMSE_imag(k), m        6. Stage 2 cross-play capture matrices (mean across seeds)

  pixi run python scripts/make_tables.py --runs runs --out runs/tables.md --csv runs/tables.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
import sys
from collections import defaultdict
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hideseek.env import constants as C  # noqa: E402
from hideseek.eval.metrics import bootstrap_ci  # noqa: E402

LEARNED = ("dreamer", "ppo")
PATH_RE = re.compile(r"(?:^|/)(?P<method>[^/]+)/(?P<role>seeker|hider)/s(?P<seed>\d+)/eval/[^/]+\.json$")
CHAIN_RE = re.compile(r"(?:^|/)s2/(?P<method>[^/]+)/s(?P<seed>\d+)/eval/[^/]+\.json$")
IMAG_K = (1, 5, 10, 15)


def nan(x: Any) -> float:
    """JSON null / missing -> NaN."""
    return float("nan") if x is None else float(x)


def dig(d: Any, *keys: Any) -> float:
    """Nested lookup that returns NaN when any key is missing."""
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        elif isinstance(d, list) and isinstance(k, int) and -len(d) <= k < len(d):
            d = d[k]
        else:
            return float("nan")
    return nan(d) if not isinstance(d, (dict, list)) else float("nan")


# ----------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------
def find_eval_jsons(runs: pathlib.Path) -> list[pathlib.Path]:
    """Every ``eval/*.json`` below ``runs`` (sorted)."""
    return sorted(p for p in runs.rglob("*.json") if p.parent.name == "eval")


def _spec_kind(spec: str) -> str:
    return spec.split(":", 1)[0]


def describe_eval(path: pathlib.Path, d: dict, runs: pathlib.Path) -> Optional[dict]:
    """Group key + seed of one evaluation JSON, or None if it is not one."""
    if "results" not in d or "seeker" not in d or "hider" not in d:
        return None
    learned = [r for r in C.ROLE_NAMES if _spec_kind(d[r]) in LEARNED]
    role = learned[0] if learned else "seeker"
    opp_role = "hider" if role == "seeker" else "seeker"
    meta = (d.get("run_meta") or {}).get(role) or {}
    rel = path.relative_to(runs).as_posix()
    m = PATH_RE.search(rel)
    if learned:
        method = meta.get("method") or (m.group("method") if m else _spec_kind(d[role]))
        seed = meta.get("seed", int(m.group("seed")) if m else None)
    else:
        method, seed = d[role], None  # scripted vs scripted: one row, no seeds
    opp = d[opp_role]
    if _spec_kind(opp) in LEARNED:
        om = (d.get("run_meta") or {}).get(opp_role) or {}
        opp = f"{om.get('method') or _spec_kind(opp)}:{pathlib.Path(opp.split(':', 1)[1]).stem}"
    return {"method": str(method), "role": role, "opponent": opp, "ckpt": path.stem, "seed": seed}


def load(runs: pathlib.Path, log: Callable[[str], None] = print) -> tuple[dict, dict]:
    """(evaluations, crossplays).

    evaluations: {(method, role, opponent, ckpt, mode): {seed: result dict}}
    crossplays: {(method, file stem): {seed: crossplay dict}}
    """
    evals: dict = defaultdict(dict)
    cross: dict = defaultdict(dict)
    mtimes: dict = {}
    for path in find_eval_jsons(runs):
        try:
            d = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            log(f"note: skipping unreadable {path}: {e}")
            continue
        if not isinstance(d, dict):
            continue
        if "hiders" in d and "capture_rate" in d:
            rel = path.relative_to(runs).as_posix()
            m = CHAIN_RE.search(rel)
            meta = next((v for v in (d.get("run_meta") or {}).values() if v), {}) or {}
            method = m.group("method") if m else meta.get("method") or "?"
            seed = int(m.group("seed")) if m else None
            key = (method, path.stem)
            if seed in cross[key]:
                log(f"note: duplicate cross-play {key} seed {seed}; keeping {path}")
            cross[key][seed] = d
            continue
        info = describe_eval(path, d, runs)
        if info is None:
            continue
        for mode, res in d["results"].items():
            key = (info["method"], info["role"], info["opponent"], info["ckpt"], mode)
            seed = info["seed"]
            mt = path.stat().st_mtime
            if seed in evals[key]:
                if mt < mtimes[key, seed][0]:
                    log(f"note: {key} seed {seed}: keeping newer {mtimes[key, seed][1]} over {path}")
                    continue
                log(f"note: {key} seed {seed}: {path} replaces {mtimes[key, seed][1]}")
            evals[key][seed] = res
            mtimes[key, seed] = (mt, path)
    return dict(evals), dict(cross)


# ----------------------------------------------------------------------------------------------
# Cells
# ----------------------------------------------------------------------------------------------
def summarize(values: Sequence[float], rng_seed: int = 0) -> dict:
    """Mean and 95% bootstrap CI across seeds (NaN values dropped)."""
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    mean, lo, hi = bootstrap_ci(vals, np.random.default_rng(rng_seed))
    return {"mean": mean, "lo": lo, "hi": hi, "n": len(vals)}


def fmt(s: dict, digits: int = 3) -> str:
    """``mean ± half-width`` (n ≥ 2), ``mean`` (n = 1) or ``–``."""
    if s["n"] == 0:
        return "–"
    if s["n"] == 1:
        return f"{s['mean']:.{digits}f}"
    half = max(s["mean"] - s["lo"], s["hi"] - s["mean"])
    return f"{s['mean']:.{digits}f} ± {half:.{digits}f}"


Column = tuple[str, Callable[[dict, str], float]]  # (header, f(overall result, agent role) -> value)

TASK_COLS: list[Column] = [
    ("capture", lambda o, r: dig(o, "capture_rate")),
    ("tag-1", lambda o, r: dig(o, "tag1_rate")),
    ("steps to tag 2", lambda o, r: dig(o, "steps_to_tag2")),
    ("survival", lambda o, r: dig(o, "hider_survival_ratio")),
    ("tag gap (med)", lambda o, r: dig(o, "tag_gap_median")),
    ("occl.", lambda o, r: dig(o, "occlusion_fraction", r)),
    ("occl. after contact", lambda o, r: dig(o, "occlusion_after_contact_fraction", r)),
    ("onsets/ep", lambda o, r: dig(o, "occlusion_onsets_per_episode", r)),
]
PROBE_COLS: list[Column] = [
    ("RMSE_occ (m)", lambda o, r: dig(o, "probe", r, "rmse_occ_m")),
    ("RMSE_vis (m)", lambda o, r: dig(o, "probe", r, "rmse_vis_m")),
    ("RMSE tag window (m)", lambda o, r: dig(o, "probe_analysis", r, "rmse_tag_window_m")),
    ("RMSE 0-4 after onset (m)", lambda o, r: _since_onset(o, r, 0, 5)),
    ("RMSE 10+ after onset (m)", lambda o, r: _since_onset(o, r, 10, None)),
]
IMAG_COLS: list[Column] = [(f"mean k={k}", (lambda k: lambda o, r: dig(o, "probe", r, "rmse_imag_mean_m", k - 1))(k))
                           for k in IMAG_K] + \
                          [(f"best-of-16 k={k}", (lambda k: lambda o, r: dig(o, "probe", r, "rmse_imag_best_m", k - 1))(k))
                           for k in IMAG_K]
ANALYSIS_COLS: list[Column] = [
    ("cos to true", lambda o, r: dig(o, "intercept_vs_trail", "cos_true_mean")),
    ("cos to last seen", lambda o, r: dig(o, "intercept_vs_trail", "cos_last_mean")),
    ("true closer", lambda o, r: dig(o, "intercept_vs_trail", "true_closer_fraction")),
    ("LOS breaks/ep", lambda o, r: dig(o, "hider_behavior", "los_breaks_per_episode")),
    ("reversal rate hidden", lambda o, r: dig(o, "hider_behavior", "reversal_rate_hidden")),
    ("time hidden (s/ep)", lambda o, r: dig(o, "hider_behavior", "time_hidden_s_per_episode")),
]


def _since_onset(o: dict, role: str, lo: int, hi: Optional[int]) -> float:
    """Pooled RMSE (m) over since-onset bins [lo, hi), from the per-bin RMSE and counts."""
    pa = (o.get("probe_analysis") or {}).get(role) or {}
    rm, n = pa.get("rmse_since_onset_m"), pa.get("since_onset_n")
    if not rm or not n:
        return float("nan")
    sse = cnt = 0.0
    for r, k in list(zip(rm, n))[lo:hi]:
        if r is not None and k:
            sse += (r / C.POS_NORM) ** 2 * k
            cnt += k
    return C.POS_NORM * math.sqrt(sse / cnt) if cnt else float("nan")


def table(evals: dict, cols: Sequence[Column], mode: str, rows: Optional[Iterable] = None,
          pick: Callable[[dict], dict] = lambda res: res.get("overall", {})) -> tuple[list[str], list[list[str]], list[dict]]:
    """Header, Markdown rows and long-format records for one table."""
    header = ["method", "role", "opponent", "ckpt", "seeds"] + [c[0] for c in cols]
    md, long = [], []
    for key in sorted(rows if rows is not None else evals):
        method, role, opp, ckpt, m = key
        if m != mode:
            continue
        per_seed = evals[key]
        row = [method, role, opp, ckpt, str(len(per_seed))]
        for name, f in cols:
            s = summarize([f(pick(res), role) for res in per_seed.values()])
            row.append(fmt(s))
            long.append({"method": method, "role": role, "opponent": opp, "ckpt": ckpt, "mode": mode,
                         "metric": name, **s})
        if any(c != "–" for c in row[5:]):
            md.append(row)
    return header, md, long


def markdown(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return "_no data_\n"
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def crossplay_tables(cross: dict) -> tuple[str, list[dict]]:
    """Capture-rate matrices (Hider gen rows × Seeker gen columns), mean across seeds."""
    parts, long = [], []
    for (method, stem), per_seed in sorted(cross.items()):
        ref = max(per_seed.values(), key=lambda d: len(d["hiders"]) * len(d["seekers"]))
        hiders, seekers = ref["hiders"], ref["seekers"]
        rows = []
        for i, h in enumerate(hiders):
            row = [h]
            for j, s in enumerate(seekers):
                vals = []
                for d in per_seed.values():
                    if h in d["hiders"] and s in d["seekers"]:
                        vals.append(dig(d, "capture_rate", d["hiders"].index(h), d["seekers"].index(s)))
                sm = summarize(vals)
                row.append(fmt(sm, 2))
                long.append({"method": method, "role": "crossplay", "opponent": f"{h}|{s}", "ckpt": stem,
                             "mode": ref.get("action_mode", "mode"), "metric": "capture", **sm})
            rows.append(row)
        seeds = ", ".join(str(s) for s in sorted(per_seed, key=lambda x: (x is None, x)))
        parts.append(f"**{method} — {stem}** (seeds {seeds}; capture rate, rows = Hider, columns = Seeker; "
                     f"{ref.get('episodes_per_cell', '?')} episodes per cell)\n\n" + markdown(["hider \\ seeker"] + seekers, rows))
    return "\n".join(parts) if parts else "_no data_\n", long


def build(runs: pathlib.Path, modes: Sequence[str] = ("mode",), log: Callable[[str], None] = print) -> tuple[str, list[dict]]:
    """All tables as Markdown, plus the long-format records."""
    evals, cross = load(runs, log)
    out = [f"# Evaluation tables\n\nSource: {len(find_eval_jsons(runs))} JSON files under `{runs}/**/eval/`. "
           "Cells are mean ± 95% bootstrap CI half-width across seeds (`seeds` = n).\n"]
    long: list[dict] = []
    for mode in modes:
        for title, cols in (("1. Task and occlusion metrics", TASK_COLS), ("2. Opponent-head probe", PROBE_COLS),
                            ("3. Imagination RMSE_imag(k) (m), open-loop prior from occlusion onsets", IMAG_COLS),
                            ("4. Intercept vs trail, Hider behaviour", ANALYSIS_COLS)):
            h, rows, lg = table(evals, cols, mode)
            out.append(f"## {title} [{mode} actions]\n\n" + markdown(h, rows))
            long += lg
        pcols = [(p, (lambda p: lambda res, r: dig(res, "per_preset", p, "capture_rate"))(p)) for p in C.PRESET_NAMES]
        h, rows, lg = table(evals, pcols, mode, pick=lambda res: res)
        out.append(f"## 5. Capture rate per preset [{mode} actions]\n\n" + markdown(h, rows))
        long += lg
    text, lg = crossplay_tables(cross)
    out.append("## 6. Stage 2 cross-play\n\n" + text)
    long += lg
    return "\n".join(out), long


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=pathlib.Path, default=pathlib.Path("runs"))
    ap.add_argument("--modes", nargs="+", default=["mode"], help="action modes to tabulate (mode, sample)")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Markdown file (default: stdout)")
    ap.add_argument("--csv", type=pathlib.Path, default=None, help="also write every cell as a long CSV")
    a = ap.parse_args(argv)
    text, long = build(a.runs, a.modes, log=lambda s: print(s, file=sys.stderr))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
        print(f"wrote {a.out}", file=sys.stderr)
    else:
        print(text)
    if a.csv:
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with a.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["method", "role", "opponent", "ckpt", "mode", "metric", "mean", "lo", "hi", "n"])
            w.writeheader()
            w.writerows(long)
        print(f"wrote {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
