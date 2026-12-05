"""Paired factual-error summaries. Inputs must already be human-adjudicated labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from arabic_llm.protocol import ALLOWED_LABELS, EVALUABLE_LABELS, SEED

COMPARISONS = [("MSA", "Lebanese"), ("Lebanese", "Arabizi")]


def summary_metrics(labeled: pd.DataFrame) -> pd.DataFrame:
    """Rates over evaluable labels. Ambiguous and generation_issue stay in the excluded count."""
    counts = pd.crosstab([labeled["provider"], labeled["variant"]], labeled["final_label"])
    counts = counts.reindex(columns=sorted(ALLOWED_LABELS), fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts["evaluable"] = counts[sorted(EVALUABLE_LABELS)].sum(axis=1)
    denominator = counts["evaluable"].replace(0, np.nan)
    for label, column in (
        ("incorrect", "factual_error_rate"),
        ("correct", "correct_rate"),
        ("abstention", "abstention_rate"),
        ("incomplete", "incomplete_rate"),
        ("misunderstood", "misunderstood_rate"),
    ):
        counts[column] = counts[label] / denominator
    counts["excluded"] = counts["total"] - counts["evaluable"]
    return counts


def holm_adjust(p_values: pd.Series) -> pd.Series:
    """Holm step-down adjustment. Missing p-values stay missing."""
    valid = p_values.dropna().sort_values()
    adjusted = pd.Series(np.nan, index=p_values.index, dtype=float)
    count = len(valid)
    if count:
        products = valid.to_numpy(dtype=float) * np.arange(count, 0, -1)
        adjusted.loc[valid.index] = np.minimum(1, np.maximum.accumulate(products))
    return adjusted


def paired_tests(labeled: pd.DataFrame, rng: np.random.Generator | None = None) -> pd.DataFrame:
    """McNemar tests and question-level bootstrap CIs for H1 and H2 within each model.

    The generator is advanced once per comparison, in provider-name order, so a
    full call reproduces the notebook's intervals when the same rows are passed.
    Pairs that are not evaluable on both sides are dropped and reported via n_pairs.
    """
    generator = rng if rng is not None else np.random.default_rng(SEED)
    rows = []
    for provider, group in labeled.groupby("provider", sort=True):
        wide = group.pivot(index="question_id", columns="variant", values="final_label")
        for first, second in COMPARISONS:
            if first not in wide.columns or second not in wide.columns:
                rows.append(_empty_row(provider, first, second))
                continue
            pair = wide[[first, second]]
            pair = pair[pair.isin(EVALUABLE_LABELS).all(axis=1)]
            first_error = pair[first].eq("incorrect").to_numpy(dtype=int)
            second_error = pair[second].eq("incorrect").to_numpy(dtype=int)
            difference = second_error - first_error
            worse = int((difference == 1).sum())
            better = int((difference == -1).sum())
            n_pairs = int(len(difference))
            if n_pairs:
                bootstrap = generator.choice(difference, size=(10000, n_pairs), replace=True).mean(axis=1) * 100
                low, high = np.quantile(bootstrap, [0.025, 0.975])
                delta = float(100 * difference.mean())
            else:
                low = high = delta = np.nan
            if worse + better:
                p_value = float(binomtest(worse, worse + better, 0.5).pvalue)
            elif n_pairs:
                p_value = 1.0
            else:
                p_value = np.nan
            rows.append(
                {
                    "provider": provider,
                    "comparison": f"{second} minus {first}",
                    "n_pairs": n_pairs,
                    "worse": worse,
                    "better": better,
                    "delta_pp": delta,
                    "ci_low_pp": low,
                    "ci_high_pp": high,
                    "p": p_value,
                }
            )
    tests = pd.DataFrame(rows)
    if len(tests):
        tests["p_holm"] = holm_adjust(tests["p"])
    return tests


def _empty_row(provider: str, first: str, second: str) -> dict:
    return {
        "provider": provider,
        "comparison": f"{second} minus {first}",
        "n_pairs": 0,
        "worse": 0,
        "better": 0,
        "delta_pp": np.nan,
        "ci_low_pp": np.nan,
        "ci_high_pp": np.nan,
        "p": np.nan,
    }
