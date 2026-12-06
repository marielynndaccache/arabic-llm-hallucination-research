#!/usr/bin/env python3
"""Merge one model's completed review files into responses_labeled.csv.

This follows the frozen notebook merge. It does not call a model, and it
does not read or write responses.jsonl, manifest.json, or the answer key.

Run it only after review_A.csv, review_B.csv, overlap_A.csv, and overlap_B.csv
have an allowed label on every row. If the reviewers disagreed, the first
successful run writes overlap_disagreements.csv and stops. Fill
resolved_label, then run the same command again.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

ALLOWED = {
    "correct",
    "incorrect",
    "incomplete",
    "abstention",
    "misunderstood",
    "ambiguous",
    "generation_issue",
}


def cohen_kappa(left: list[str], right: list[str]) -> float:
    """Unweighted Cohen's kappa for two complete nominal label lists."""
    if len(left) != len(right) or not left:
        return math.nan
    labels = sorted(set(left) | set(right))
    index = {label: position for position, label in enumerate(labels)}
    size = len(labels)
    matrix = [[0 for _ in range(size)] for _ in range(size)]
    for first, second in zip(left, right):
        matrix[index[first]][index[second]] += 1
    total = len(left)
    observed = sum(matrix[i][i] for i in range(size)) / total
    row_sums = [sum(matrix[i]) for i in range(size)]
    column_sums = [sum(matrix[i][j] for i in range(size)) for j in range(size)]
    expected = sum(row_sums[i] * column_sums[i] for i in range(size)) / (total * total)
    if expected == 1:
        return math.nan
    return (observed - expected) / (1 - expected)


def load(folder: Path, name: str) -> pd.DataFrame:
    path = folder / name
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing. Nothing was written.")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def require_labels(values: pd.Series, where: str) -> None:
    invalid = sorted(set(values) - ALLOWED)
    if invalid:
        raise SystemExit(
            f"STOP: {where} still has blank or invalid labels: {invalid}. "
            "Nothing was written."
        )


def merge_review(folder: Path) -> None:
    mapping = load(folder, "private_mapping.csv")
    combined = pd.concat(
        [load(folder, "review_A.csv"), load(folder, "review_B.csv")],
        ignore_index=True,
    )
    if not combined["blind_id"].is_unique or set(combined["blind_id"]) != set(mapping["blind_id"]):
        raise SystemExit("STOP: review_A and review_B do not cover each blind_id once.")
    require_labels(combined["final_label"], "review_A.csv and review_B.csv final_label")

    overlap_a = load(folder, "overlap_A.csv")
    overlap_b = load(folder, "overlap_B.csv")
    if (
        not overlap_a["blind_id"].is_unique
        or not overlap_b["blind_id"].is_unique
        or set(overlap_a["blind_id"]) != set(overlap_b["blind_id"])
        or not set(overlap_a["blind_id"]) <= set(mapping["blind_id"])
    ):
        raise SystemExit("STOP: overlap_A.csv and overlap_B.csv are not the same blinded sample.")
    overlap = overlap_a[["blind_id", "label", "notes"]].merge(
        overlap_b[["blind_id", "label", "notes"]],
        on="blind_id",
        suffixes=("_A", "_B"),
        validate="one_to_one",
    )
    require_labels(overlap["label_A"], "overlap_A.csv label")
    require_labels(overlap["label_B"], "overlap_B.csv label")

    agreed = overlap["label_A"].eq(overlap["label_B"])
    kappa = cohen_kappa(overlap["label_A"].tolist(), overlap["label_B"].tolist())
    print(f"Rows in the overlap: {len(overlap)}")
    print(f"Raw agreement: {agreed.mean():.4f}")
    print(f"Cohen kappa: {kappa:.4f}" if math.isfinite(kappa) else "Cohen kappa: undefined")
    overlap.to_csv(folder / "independent_agreement.csv", index=False, encoding="utf-8-sig")

    disagreement = overlap.loc[~agreed].merge(
        overlap_a.drop(columns=["label", "notes"]),
        on="blind_id",
        validate="one_to_one",
    )
    disagreement["resolved_label"] = ""
    disagreement["resolution_notes"] = ""
    resolved = None
    if len(disagreement):
        path = folder / "overlap_disagreements.csv"
        if not path.exists():
            disagreement.to_csv(path, index=False, encoding="utf-8-sig")
            raise SystemExit(
                f"STOP: Wrote {path} with blank resolved_label. "
                "Agree on one allowed label per row, then rerun this command. "
                "responses_labeled.csv was not written."
            )
        resolved = load(folder, path.name)
        if (
            not resolved["blind_id"].is_unique
            or set(resolved["blind_id"]) != set(disagreement["blind_id"])
            or "resolved_label" not in resolved
            or "resolution_notes" not in resolved
        ):
            raise SystemExit("STOP: overlap_disagreements.csv does not match the current disagreements.")
        require_labels(resolved["resolved_label"], "overlap_disagreements.csv resolved_label")

    combined["label_origin"] = "human_review"
    kept_suggestion = combined["suggested_label"].eq(combined["final_label"]) & combined["suggested_label"].ne(
        "generation_issue"
    )
    combined.loc[kept_suggestion, "label_origin"] = "automatic_provisional"
    decisions = overlap.loc[agreed].set_index("blind_id")["label_A"].to_dict()
    if resolved is not None:
        decisions.update(resolved.set_index("blind_id")["resolved_label"].to_dict())
    mask = combined["blind_id"].isin(decisions)
    combined.loc[mask, "final_label"] = combined.loc[mask, "blind_id"].map(decisions)
    combined.loc[mask, "label_origin"] = "independent_double_review"
    require_labels(combined["final_label"], "final labels after overlap resolution")
    labeled = combined.merge(mapping, on="blind_id", validate="one_to_one")
    destination = folder / "responses_labeled.csv"
    labeled.to_csv(destination, index=False, encoding="utf-8-sig")
    print(f"Saved {len(labeled)} rows to {destination}")
    print(labeled["label_origin"].value_counts().to_dict())


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python merge_annotations.py <review folder for one model>")
        return 2
    folder = Path(sys.argv[1])
    if not folder.is_dir():
        print(f"STOP: {folder} is not a directory.")
        return 2
    merge_review(folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
