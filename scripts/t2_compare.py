#!/usr/bin/env python
"""Break down the T2 result (R5 adapter vs gpt-5.5) from the committed predictions.

    python scripts/t2_compare.py        # rewrites results/t2/r5_vs_gpt-5.5.json

Needs no dataset, GPU or API key: both predictions files carry the gold label. It reports
where the overall difference comes from, how it changes without the bucket that
contributes most, and the fantasy-point error on eval_lite's 18 whole games (the top-up
plays come from games that are only partly sampled, so game totals mean nothing there).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from playparse.eval.bootstrap import paired_diff_ci  # noqa: E402
from playparse.eval.metrics import build_stat_table, metrics_from_sums, score_example  # noqa: E402
from playparse.ffscore.schema import PlayLabel  # noqa: E402

ARMS = {"r5": "results/eval_lite/r5_full", "gpt-5.5": "results/eval_lite/r4_gpt-5.5"}
OUT = REPO / "results/t2/r5_vs_gpt-5.5.json"
WHOLE_GAME_MIN_PLAYS = 100  # whole games have 119+ plays here, partly sampled ones at most 6


def load(arm: str) -> dict[str, dict]:
    with open(REPO / ARMS[arm] / "predictions.jsonl", encoding="utf-8") as f:
        return {r["key"]: r for r in map(json.loads, f)}


def compare(a: dict[str, dict], b: dict[str, dict], keys: list[str], metric: str = "exact_match") -> dict:
    def table(p):
        golds = [PlayLabel.from_json(p[k]["gold"]) for k in keys]
        scores = [score_example(g, p[k]["raw"]) for g, k in zip(golds, keys)]
        return build_stat_table([p[k]["game_id"] for k in keys], [p[k]["bucket"] for k in keys], golds, scores)

    ta, tb = table(a), table(b)
    d = paired_diff_ci(ta.overall, tb.overall, metrics_from_sums, n_boot=2000, seed=0)[metric]
    return {"n": len(keys), "r5": float(metrics_from_sums(ta.overall.sum(axis=0))[metric]),
            "gpt-5.5": float(metrics_from_sums(tb.overall.sum(axis=0))[metric]),
            "diff": {k: d[k] for k in ("point", "lo", "hi")}}


def main() -> int:
    a, b = load("r5"), load("gpt-5.5")
    if a.keys() != b.keys() or any(a[k]["gold"] != b[k]["gold"] for k in a):
        raise SystemExit("the two runs were not scored on the same plays and labels")
    keys = sorted(a)
    per_game = Counter(a[k]["game_id"] for k in keys)
    whole = [k for k in keys if per_game[a[k]["game_id"]] >= WHOLE_GAME_MIN_PLAYS]
    only = {"r5": Counter(), "gpt-5.5": Counter()}
    for k in keys:
        if a[k]["exact"] != b[k]["exact"]:
            only["r5" if a[k]["exact"] else "gpt-5.5"][a[k]["bucket"]] += 1
    res = {
        "inputs": ARMS,
        "correct": {"r5": sum(a[k]["exact"] for k in keys), "gpt-5.5": sum(b[k]["exact"] for k in keys)},
        "only_one_correct": {m: {"total": sum(c.values()), **dict(sorted(c.items()))} for m, c in only.items()},
        "exact_match": {
            "all": compare(a, b, keys),
            "without_penalty_stands": compare(a, b, [k for k in keys if a[k]["bucket"] != "penalty_stands"]),
            "whole_games": compare(a, b, whole),
        },
        "fantasy_point_mae_whole_games": compare(a, b, whole, "fp_mae"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
