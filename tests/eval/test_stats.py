from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eval.quality.stats import bootstrap_ci, compare_systems, holm_adjust, paired_randomization_test


def test_identical_systems_have_p_one() -> None:
    scores = [0.1, 0.5, 0.9, 0.3]
    assert paired_randomization_test(scores, scores) == 1.0


def test_consistent_large_difference_is_significant() -> None:
    rng = np.random.default_rng(0)
    a = rng.uniform(0.4, 0.6, size=200)
    b = a - 0.1
    assert paired_randomization_test(a, b, n_resamples=2000) < 0.001


def test_pure_noise_is_not_significant() -> None:
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 1, size=300)
    b = a + rng.normal(0, 0.05, size=300) * rng.choice([-1, 1], size=300)
    assert paired_randomization_test(a, b, n_resamples=2000) > 0.05


def test_randomization_test_is_deterministic_for_a_seed() -> None:
    a, b = [0.2, 0.4, 0.6, 0.1, 0.9], [0.1, 0.5, 0.4, 0.1, 0.7]
    assert paired_randomization_test(a, b, seed=7) == paired_randomization_test(a, b, seed=7)


def test_holm_matches_hand_computed_example() -> None:
    # Sorted p: 0.01, 0.02, 0.04 -> 3*0.01=0.03, 2*0.02=0.04, 1*0.04=0.04
    assert holm_adjust([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_holm_is_monotone_and_capped() -> None:
    assert holm_adjust([0.5, 0.6]) == pytest.approx([1.0, 1.0])
    assert holm_adjust([]) == []


def test_bootstrap_ci_brackets_the_mean() -> None:
    values = np.linspace(0, 1, 101)
    low, high = bootstrap_ci(values, n_resamples=2000)
    assert low < values.mean() < high
    assert high - low < 0.2


def test_compare_systems_rejects_different_query_sets() -> None:
    a = pd.DataFrame({"query_id": ["1", "2"], "nDCG@10": [0.1, 0.2]})
    b = pd.DataFrame({"query_id": ["1", "3"], "nDCG@10": [0.1, 0.2]})
    with pytest.raises(ValueError, match="different query set"):
        compare_systems({"a": a, "b": b}, "nDCG@10")


def test_compare_systems_reports_pairs_with_holm() -> None:
    ids = [str(i) for i in range(50)]
    frames = {
        name: pd.DataFrame({"query_id": ids, "nDCG@10": np.full(50, value)})
        for name, value in {"x": 0.5, "y": 0.5, "z": 0.9}.items()
    }
    summary, pairs = compare_systems(frames, "nDCG@10", n_resamples=500)
    assert summary["system"].iloc[0] == "z"
    assert len(pairs) == 3
    xy = pairs[(pairs.system_a == "x") & (pairs.system_b == "y")].iloc[0]
    assert xy["p_value"] == 1.0 and not xy["significant_0.05"]
