"""Diagnostic analysis of the existing RQ2 held-out predictions.

No fitting, relabelling, threshold selection or test-set tuning takes place.
"""

import numpy as np
import pandas as pd

MODELS = {
    "A": "A_review",
    "B": "B_review_plot",
    "C": "C_review_similarity",
    "D": "D_review_plot_similarity",
}
COMPARISONS = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]
TRANSITIONS = ["corrected", "introduced", "persistent_error", "both_correct"]


def align_predictions(predictions, test_reviews):
    """Require every model to cover exactly the original ordered test rows."""
    required = {"configuration", "group_by", "test_row", "movie_id",
                "y_true", "y_pred", "y_score"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if set(predictions["group_by"]) != {"review_text"}:
        raise ValueError("Expected the review-text-grouped holdout only.")
    if set(predictions["configuration"]) != set(MODELS.values()):
        raise ValueError("Expected exactly the four RQ2 configurations.")
    n = len(test_reviews)
    if n == 0 or test_reviews["is_spoiler"].isna().any():
        raise ValueError("Invalid test labels.")
    if not test_reviews["is_spoiler"].isin([0, 1]).all():
        raise ValueError("Test labels must be binary.")
    aligned = pd.DataFrame({
        "test_row": np.arange(n),
        "movie_id": test_reviews["movie_id"].astype(str).to_numpy(),
        "y_true": test_reviews["is_spoiler"].astype(int).to_numpy(),
    })
    for short, name in MODELS.items():
        part = predictions.loc[predictions["configuration"].eq(name)].sort_values("test_row")
        if not np.array_equal(part["test_row"].to_numpy(), aligned["test_row"].to_numpy()):
            raise ValueError(f"{name}: missing, duplicate or invalid test_row values.")
        if not np.array_equal(part["movie_id"].astype(str).to_numpy(), aligned["movie_id"].to_numpy()):
            raise ValueError(f"{name}: movie IDs do not match the saved test split.")
        if not np.array_equal(part["y_true"].to_numpy(), aligned["y_true"].to_numpy()):
            raise ValueError(f"{name}: labels do not match the saved test split.")
        if not part["y_pred"].isin([0, 1]).all():
            raise ValueError(f"{name}: predictions must be binary.")
        scores = part["y_score"].to_numpy(dtype=float)
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError(f"{name}: invalid prediction scores.")
        aligned[f"pred_{short}"] = part["y_pred"].to_numpy(dtype=int)
        aligned[f"score_{short}"] = scores
    return aligned


def error_counts(aligned):
    """Confusion counts and class-conditional error rates for each configuration."""
    rows = []
    y = aligned["y_true"].to_numpy()
    for short, name in MODELS.items():
        pred = aligned[f"pred_{short}"].to_numpy()
        tn = int(((y == 0) & (pred == 0)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        tp = int(((y == 1) & (pred == 1)).sum())
        rows.append({"configuration": name, "tn": tn, "fp": fp, "fn": fn,
                     "tp": tp, "total_errors": fp + fn,
                     "fpr": fp / (fp + tn) if fp + tn else np.nan,
                     "fnr": fn / (fn + tp) if fn + tp else np.nan})
    return pd.DataFrame(rows)


def verify_saved_counts(counts, saved_metrics):
    """Cross-check the predictions against the saved held-out confusion matrices."""
    cols = ["tn", "fp", "fn", "tp"]
    a = counts.set_index("configuration")[cols].sort_index()
    b = saved_metrics.set_index("configuration")[cols].sort_index()
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def compare_pair(aligned, baseline, extended):
    """Classify prediction changes for an ordered pair of models."""
    if baseline not in MODELS or extended not in MODELS or baseline == extended:
        raise ValueError("Choose two distinct model codes A, B, C or D.")
    base_correct = aligned[f"pred_{baseline}"].eq(aligned["y_true"])
    ext_correct = aligned[f"pred_{extended}"].eq(aligned["y_true"])
    return pd.DataFrame({
        "test_row": aligned["test_row"],
        "y_true": aligned["y_true"],
        "comparison": f"{baseline}_to_{extended}",
        "transition": np.select(
            [~base_correct & ext_correct, base_correct & ~ext_correct,
             ~base_correct & ~ext_correct, base_correct & ext_correct],
            TRANSITIONS, default="invalid"),
        "score_change": aligned[f"score_{extended}"] - aligned[f"score_{baseline}"],
    })


def transition_counts(aligned):
    """Count corrected/introduced errors separately for each true class."""
    pieces = []
    for base, ext in COMPARISONS:
        pair = compare_pair(aligned, base, ext)
        counts = (pair.groupby(["comparison", "y_true", "transition"]).size()
                  .unstack("transition", fill_value=0)
                  .reindex(columns=TRANSITIONS, fill_value=0).reset_index())
        counts.columns.name = None
        counts["net_additional_errors"] = counts["introduced"] - counts["corrected"]
        pieces.append(counts)
    return pd.concat(pieces, ignore_index=True)


def sample_error_cases(aligned, seed=67):
    """Fixed-seed stratified diagnostic sample; not a dataset prevalence audit.

    Sample three per true class per transition for A->C, two for A->B,
    and two persistent A->C errors per true class. A row may appear in
    more than one stratum, so return membership separately from unique cases.
    """
    selected = []
    rng = np.random.default_rng(seed)
    plans = [("A", "C", ("corrected", "introduced"), 3),
             ("A", "B", ("corrected", "introduced"), 2),
             ("A", "C", ("persistent_error",), 2)]
    for base, ext, transitions, n in plans:
        pair = compare_pair(aligned, base, ext)
        for transition in transitions:
            for label in (0, 1):
                pool = pair.loc[pair["transition"].eq(transition) & pair["y_true"].eq(label)]
                if pool.empty:
                    continue
                selected.append(pool.sample(n=min(n, len(pool)),
                                            random_state=int(rng.integers(0, 2**31 - 1))))
    if not selected:
        raise ValueError("No errors/disagreements to sample.")
    membership = pd.concat(selected, ignore_index=True)
    cases = aligned.loc[aligned["test_row"].isin(membership["test_row"])].copy()
    tags = membership.assign(tag=lambda x: x["comparison"] + ":" + x["transition"])
    tags = tags.groupby("test_row")["tag"].agg("; ".join).rename("sample_strata")
    cases = cases.merge(tags, on="test_row", validate="one_to_one")
    return cases, membership


def subgroup_error_rates(aligned, subgroup, subgroup_name):
    """Describe errors within an observed subgroup; no causal interpretation."""
    if len(subgroup) != len(aligned):
        raise ValueError("Subgroup values must follow aligned test row order.")
    data = aligned.assign(subgroup=np.asarray(subgroup))
    if data["subgroup"].isna().any():
        raise ValueError("Subgroup values cannot be missing.")
    rows = []
    for group, part in data.groupby("subgroup", sort=False):
        counts = error_counts(part)
        counts.insert(0, "subgroup", str(group))
        counts.insert(0, "dimension", subgroup_name)
        counts["n"] = len(part)
        counts["spoiler_prevalence"] = part["y_true"].mean()
        rows.append(counts)
    return pd.concat(rows, ignore_index=True)
