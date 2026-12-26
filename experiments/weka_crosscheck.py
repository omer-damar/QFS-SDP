"""Cross-check our MVFS rankers against real Weka 3.8.1 (the version used by Borandag et al.).

Usage (Weka jars are not part of the repo; Java 8+ required):
    python experiments/weka_crosscheck.py --weka-cp "path\\weka.jar;path\\bounce-0.18.jar;..."

For every PROMISE dataset and each of the four rankers, Weka's ranked list (merit per
attribute) is compared with our scores: largest absolute merit difference, whether the full
ranking is identical, and whether the top-N sets (N = 20, 15, 10, 5) and the MVFS vote counts
are identical. Output: results/checks/weka_crosscheck.csv
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from qfs_sdp.data import DATASETS, PROMISE_COLUMNS, SOURCES, load_dataset
from qfs_sdp.fs_mvfs import ranker_scores, vote_counts, weka_ranking

WEKA_EVALUATORS = {
    "IG": "weka.attributeSelection.InfoGainAttributeEval",
    "SU": "weka.attributeSelection.SymmetricalUncertAttributeEval",
    "RLF": "weka.attributeSelection.ReliefFAttributeEval",
    "CO": "weka.attributeSelection.CorrelationAttributeEval",
}
LINE = re.compile(r"^\s*(-?[0-9.Ee+-]+)\s+(\d+)\s+(\S+)\s*$")


def weka_rank(cp: str, evaluator: str, arff: Path) -> list[tuple[str, float]]:
    out = subprocess.run(
        ["java", "-cp", cp, evaluator, "-s", "weka.attributeSelection.Ranker", "-i", str(arff)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    block = out.split("Ranked attributes:")[1].split("Selected attributes")[0]
    rows = [LINE.match(line) for line in block.splitlines()]
    return [(m.group(3), float(m.group(1))) for m in rows if m]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weka-cp", required=True)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="results/checks")
    args = ap.parse_args()
    lookup = {c.lower(): c for c in PROMISE_COLUMNS}
    rows, votes_rows = [], []
    for ds in DATASETS:
        X, y = load_dataset(ds, "promise", args.raw)
        ours = ranker_scores(X.to_numpy(), y)
        arff = Path(args.raw) / SOURCES["promise"][ds].relpath
        weka_orders = {}
        for name, ev in WEKA_EVALUATORS.items():
            ranked = weka_rank(args.weka_cp, ev, arff)
            w_order = [list(X.columns).index(lookup[a.lower()]) for a, _ in ranked]
            w_merit = np.zeros(X.shape[1])
            for idx, (_, merit) in zip(w_order, ranked, strict=True):
                w_merit[idx] = merit
            weka_orders[name] = w_order  # Weka's printed order (merits are rounded in print)
            o_order = weka_ranking(ours[name])
            rows.append({
                "dataset": ds, "ranker": name,
                "max_abs_merit_diff": float(np.max(np.abs(w_merit - ours[name]))),
                "ranking_identical": o_order == w_order,
                **{f"top{n}_identical": set(o_order[:n]) == set(w_order[:n])
                   for n in (20, 15, 10, 5)},
            })  # fmt: skip
            print(f"{ds} {name}: max|Δmerit|={rows[-1]['max_abs_merit_diff']:.2e} "
                  f"ranking identical={rows[-1]['ranking_identical']}")  # fmt: skip
        # MVFS vote counts from Weka's own top-N lists vs ours
        for n_top in (20, 15, 10, 5):
            w_votes = np.zeros(X.shape[1], dtype=int)
            for order in weka_orders.values():
                w_votes[order[:n_top]] += 1
            o_votes = vote_counts(ours, n_top, X.shape[1])
            votes_rows.append({
                "dataset": ds, "n_top": n_top,
                **{f"count_{v}of4_weka": int((w_votes >= v).sum()) for v in (2, 3, 4)},
                **{f"count_{v}of4_ours": int((o_votes >= v).sum()) for v in (2, 3, 4)},
                "votes_identical": bool((w_votes == o_votes).all()),
            })  # fmt: skip
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "weka_crosscheck.csv", index=False)
    pd.DataFrame(votes_rows).to_csv(out / "weka_crosscheck_votes.csv", index=False)
    print(pd.DataFrame(votes_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
