"""Significance testing for retrieval comparisons.

All tests are *paired* over queries: every system is scored on the same query
set, and comparisons use per-query metric differences. This is the standard
treatment in IR evaluation (Smucker, Allan & Carterette, CIKM 2007).

- `paired_randomization_test`: two-sided sign-flip permutation test on the mean
  per-query difference.
- `bootstrap_ci`: percentile bootstrap confidence interval for a mean.
- `holm_adjust`: Holm–Bonferroni step-down correction across a family of tests.
- `compare_systems`: all pairwise comparisons for one dataset and metric, read
  from the per-query CSVs written by `run_quality.py` and `offline.py`.

Usage:
    python -m eval.quality.stats --dataset scifact --metric nDCG@10
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 20260618


def paired_randomization_test(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> float:
    """Two-sided p-value for H0: mean(a - b) == 0, by random sign flips.

    Under H0 the system labels are exchangeable within each query, so each
    per-query difference is equally likely to have either sign. Uses the
    (count + 1) / (n + 1) estimator so p is never exactly zero.
    """
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diffs.ndim != 1 or diffs.size == 0:
        raise ValueError("Need two equal-length, non-empty score vectors.")
    observed = abs(diffs.mean())
    if np.all(diffs == 0):
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, diffs.size))
    null_means = np.abs((signs * diffs).mean(axis=1))
    # Small tolerance so floating-point noise does not drop ties.
    extreme = int(np.sum(null_means >= observed - 1e-12))
    return (extreme + 1) / (n_resamples + 1)


def bootstrap_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of `values`."""
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size == 0:
        raise ValueError("Need a non-empty score vector.")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, data.size, size=(n_resamples, data.size))
    means = data[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values, returned in the input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p, kind="stable")
    adjusted_sorted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, value)
        adjusted_sorted[rank] = running_max
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def load_per_query(per_query_dir: Path, dataset: str) -> dict[str, pd.DataFrame]:
    prefix = f"{dataset.replace('/', '_')}__"
    systems: dict[str, pd.DataFrame] = {}
    for path in sorted(per_query_dir.glob(f"{prefix}*.csv")):
        systems[path.stem[len(prefix):]] = pd.read_csv(path, dtype={"query_id": str})
    return systems


def compare_systems(
    systems: dict[str, pd.DataFrame],
    metric: str,
    confidence: float = 0.95,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-system means with CIs, and all pairwise paired tests with Holm correction.

    Every system must cover exactly the same query ids; a mismatch means the
    runs are not comparable and raises instead of silently intersecting.
    """
    if len(systems) < 1:
        raise ValueError("No per-query results found.")
    series = {name: frame.set_index("query_id")[metric].sort_index() for name, frame in systems.items()}
    reference_ids = next(iter(series.values())).index
    for name, values in series.items():
        if not values.index.equals(reference_ids):
            raise ValueError(f"System '{name}' was scored on a different query set.")

    summary_rows = []
    for name, values in series.items():
        low, high = bootstrap_ci(values.to_numpy(), confidence, n_resamples, seed)
        summary_rows.append(
            {"system": name, "queries": len(values), "mean": float(values.mean()), "ci_low": low, "ci_high": high}
        )
    summary = pd.DataFrame(summary_rows).sort_values("mean", ascending=False).reset_index(drop=True)

    pair_rows = []
    for name_a, name_b in itertools.combinations(sorted(series), 2):
        a, b = series[name_a].to_numpy(), series[name_b].to_numpy()
        diffs = a - b
        low, high = bootstrap_ci(diffs, confidence, n_resamples, seed)
        pair_rows.append(
            {
                "system_a": name_a,
                "system_b": name_b,
                "mean_diff": float(diffs.mean()),
                "diff_ci_low": low,
                "diff_ci_high": high,
                "p_value": paired_randomization_test(a, b, n_resamples, seed),
            }
        )
    pairs = pd.DataFrame(pair_rows)
    if not pairs.empty:
        pairs["p_holm"] = holm_adjust(pairs["p_value"].tolist())
        pairs["significant_0.05"] = pairs["p_holm"] < 0.05
    return summary, pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired significance tests over per-query results.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--metric", default="nDCG@10")
    parser.add_argument("--per-query-dir", default="eval/results/quality/per_query", type=Path)
    parser.add_argument("--systems", nargs="*", help="Restrict to these systems (default: all found).")
    parser.add_argument("--resamples", default=DEFAULT_RESAMPLES, type=int)
    parser.add_argument("--seed", default=DEFAULT_SEED, type=int)
    parser.add_argument("--output-dir", default="eval/results/quality/stats", type=Path)
    args = parser.parse_args()

    systems = load_per_query(args.per_query_dir, args.dataset)
    if args.systems:
        missing = [s for s in args.systems if s not in systems]
        if missing:
            raise SystemExit(f"No per-query results for {missing}. Found: {sorted(systems)}")
        systems = {name: systems[name] for name in args.systems}

    summary, pairs = compare_systems(systems, args.metric, n_resamples=args.resamples, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset.replace('/', '_')}__{args.metric.replace('@', 'at')}"
    summary.to_csv(args.output_dir / f"{stem}__systems.csv", index=False)
    pairs.to_csv(args.output_dir / f"{stem}__pairs.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.to_string(index=False))
        print()
        print(pairs.to_string(index=False))


if __name__ == "__main__":
    main()
