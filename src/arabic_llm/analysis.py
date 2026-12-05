"""Paired factual-error summaries. Inputs must already be human-adjudicated labels."""

from __future__ import annotations

from pathlib import Path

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
    tests["p_holm"] = np.nan
    tests["holm_family"] = "incomplete"
    if len(tests) == 0:
        return tests
    expected = {
        ("ALLaM", "Lebanese minus MSA"),
        ("ALLaM", "Arabizi minus Lebanese"),
        ("Qwen", "Lebanese minus MSA"),
        ("Qwen", "Arabizi minus Lebanese"),
    }
    observed = set(zip(tests["provider"], tests["comparison"]))
    if observed == expected and not tests["p"].isna().any():
        tests["p_holm"] = holm_adjust(tests["p"])
        tests["holm_family"] = "four_primary_factual_error_comparisons"
    return tests


def cross_variant_consistency(labeled: pd.DataFrame) -> pd.DataFrame:
    """Share of questions whose three variants agree on the factual-error bit.

    A question counts only when MSA, Lebanese, and Arabizi are all evaluable.
    Agreement means all three are incorrect, or all three are not incorrect.
    """
    rows = []
    for provider, group in labeled.groupby("provider", sort=True):
        wide = group.pivot(index="question_id", columns="variant", values="final_label")
        needed = ["MSA", "Lebanese", "Arabizi"]
        if any(column not in wide.columns for column in needed):
            rows.append({"provider": provider, "n_complete": 0, "n_consistent": 0, "consistency": np.nan})
            continue
        trio = wide[needed]
        complete = trio[trio.isin(EVALUABLE_LABELS).all(axis=1)]
        if len(complete) == 0:
            rows.append({"provider": provider, "n_complete": 0, "n_consistent": 0, "consistency": np.nan})
            continue
        errors = complete.apply(lambda column: column.eq("incorrect"))
        consistent = errors.nunique(axis=1).eq(1)
        rows.append(
            {
                "provider": provider,
                "n_complete": int(len(complete)),
                "n_consistent": int(consistent.sum()),
                "consistency": float(consistent.mean()),
            }
        )
    return pd.DataFrame(rows)


def write_factual_error_chart(counts: pd.DataFrame, path: Path) -> None:
    """Grouped bar chart from human-labeled summary rates. Nothing is imputed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rates = counts["factual_error_rate"].unstack("provider").reindex(["MSA", "Lebanese", "Arabizi"]) * 100
    figure, axis = plt.subplots(figsize=(7, 4))
    rates.plot.bar(ax=axis, rot=0)
    axis.set_ylabel("Factual error rate (%)")
    axis.set_xlabel("Question variant")
    axis.set_title("Factual errors by model and language variant")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def representative_errors(labeled: pd.DataFrame, limit: int = 8) -> pd.DataFrame:
    """Human-labeled incorrect rows, in stable order. Empty when none exist."""
    columns = ["provider", "variant", "question_id", "question", "response", "final_label"]
    incorrect = labeled[labeled["final_label"].eq("incorrect")].copy()
    if incorrect.empty:
        return pd.DataFrame(columns=columns)
    available = [column for column in columns if column in incorrect.columns]
    return incorrect.sort_values(["provider", "question_id", "variant"]).head(limit)[available]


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
