"""Controlled Logistic Regression experiments for RQ2."""

import time
import warnings

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, hstack
from sklearn.exceptions import ConvergenceWarning

from .text_features import (
    generate_tfidf_folds,
    oversample_positive_indices,
)

from .text_features import create_feature_transformer
def transform_similarity_in_batches(
    transformer,
    data,
    batch_size=10_000,
):
    """Generate similarity features with bounded batch memory."""

    batches = []

    for start in range(0, len(data), batch_size):

        batch = data.iloc[start:start + batch_size]

        batches.append(
            transformer.transform(batch)
        )

    return np.vstack(batches)


def build_single_configuration(
    X,
    feature_slices,
    X_similarity,
    configuration,
):
    """Construct only the requested feature configuration."""

    valid_configurations = {
        "A_review",
        "B_review_plot",
        "C_review_similarity",
        "D_review_plot_similarity",
    }

    if configuration not in valid_configurations:
        raise ValueError(
            f"Unknown configuration: {configuration}"
        )

    X_review = select_feature_blocks(
        X,
        feature_slices,
        REVIEW_FEATURES,
    )

    blocks = [X_review]

    # Add independent plot representations if required.
    if configuration in {
        "B_review_plot",
        "D_review_plot_similarity",
    }:

        X_plot = select_feature_blocks(
            X,
            feature_slices,
            PLOT_FEATURES,
        )

        blocks.append(X_plot)

    # Add the two cosine similarity features if required.
    if configuration in {
        "C_review_similarity",
        "D_review_plot_similarity",
    }:

        blocks.append(
            csr_matrix(X_similarity[:, :2])
        )

    # Availability controls are included in every model.
    blocks.append(
        csr_matrix(X_similarity[:, 2:])
    )

    return hstack(
        blocks,
        format="csr",
    )



from .logistic_regression import create_logistic_regression
from .plot_similarity import PlotSimilarityTransformer
from .metrics import evaluate


# four independently encoded text blocks
TEXT_FEATURES = [
    "review_text",
    "review_summary",
    "plot_summary",
    "plot_synopsis",
]

REVIEW_FEATURES = [
    "review_text",
    "review_summary",
]

PLOT_FEATURES = [
    "plot_summary",
    "plot_synopsis",
]


def select_feature_blocks(X, feature_slices, columns):
    """Extract selected feature blocks from a sparse matrix."""

    indices = np.concatenate([
        np.arange(
            feature_slices[column].start,
            feature_slices[column].stop,
        )
        for column in columns
    ])

    return X[:, indices]


def build_configurations(X, feature_slices, X_similarity):
    """Construct the four controlled feature configurations."""

    X_review = select_feature_blocks(
        X, feature_slices, REVIEW_FEATURES
    )

    X_plot = select_feature_blocks(
        X, feature_slices, PLOT_FEATURES
    )

    # first two columns contain cosine similarity scores
    X_scores = csr_matrix(X_similarity[:, :2])

    # last two columns contain availability indicators
    X_availability = csr_matrix(X_similarity[:, 2:])

    # keep availability indicators constant across models
    return {
        "A_review": hstack(
            [X_review, X_availability],
            format="csr",
        ),
        "B_review_plot": hstack(
            [X_review, X_plot, X_availability],
            format="csr",
        ),
        "C_review_similarity": hstack(
            [X_review, X_scores, X_availability],
            format="csr",
        ),
        "D_review_plot_similarity": hstack(
            [X_review, X_plot, X_scores, X_availability],
            format="csr",
        ),
    }


def run_similarity_cv(
    training_data,
    k=5,
    group_by="review_text",
    random_state=67,
    C=1.0,
    max_features=5000,
    min_df=3,
    oversample_positive=True,
):
    """
    Compare four feature configurations using matched
    grouped cross-validation folds.

    All encoders are fitted before oversampling.
    Validation rows are never oversampled or used for fitting.
    """

    results = []

    folds = generate_tfidf_folds(
        training_data,
        k=k,
        group_by=group_by,
        random_state=random_state,
        feature_columns=TEXT_FEATURES,
        ngram_range=(1, 1),
        min_df=min_df,
        max_features=max_features,
        remove_spoilers=False,
        oversample_positive=False,
    )

    for fold in folds:

        fold_number = fold["fold"]
        start = time.perf_counter()

        print(
            f"\n--- Fold {fold_number}/{k} ---",
            flush=True,
        )

        # retrieve the original, non-oversampled rows
        fold_train = training_data.iloc[fold["train_idx"]]
        fold_val = training_data.iloc[fold["val_idx"]]

        # fit our additional transformer on training data
        similarity = PlotSimilarityTransformer(
            ngram_range=(1, 1),
            min_df=min_df,
            max_features=max_features,
        )

        X_sim_train = similarity.fit_transform(fold_train)
        X_sim_val = similarity.transform(fold_val)

        # build all four feature configurations
        train_configs = build_configurations(
            fold["X_train"],
            fold["feature_slices"],
            X_sim_train,
        )

        val_configs = build_configurations(
            fold["X_val"],
            fold["feature_slices"],
            X_sim_val,
        )

        y_train = fold["y_train"]
        y_val = fold["y_val"]

        # generate oversampling indices only once per fold
        if oversample_positive:
            sampled_indices = oversample_positive_indices(
                y_train, random_state
            )
        else:
            sampled_indices = np.arange(len(y_train))

        for name in train_configs:

            model_start = time.perf_counter()

            X_train = train_configs[name][sampled_indices]
            X_val = val_configs[name]

            y_sampled = y_train[sampled_indices]

            model = create_logistic_regression(
                penalty="l2",
                C=C,
                random_state=random_state,
                max_iter=1000,
                tol=1e-3,
            )

            # detect whether the optimiser converged
            with warnings.catch_warnings(record=True) as caught:

                warnings.simplefilter(
                    "always",
                    ConvergenceWarning,
                )

                model.fit(X_train, y_sampled)

            converged = not any(
                issubclass(w.category, ConvergenceWarning)
                for w in caught
            )

            predictions = model.predict(X_val)
            probabilities = model.predict_proba(X_val)[:, 1]

            # reuse the team's shared evaluation function
            scores = evaluate(
                y_val,
                predictions,
                probabilities,
            )

            # existing pr_auc key actually stores AP
            scores["average_precision"] = scores.pop("pr_auc")

            results.append({
                "configuration": name,
                "fold": fold_number,
                "group_by": group_by,
                "C": C,
                "n_features": X_train.shape[1],
                "converged": converged,
                "seconds": time.perf_counter() - model_start,
                **scores,
            })

            print(
                f"{name}: "
                f"Macro-F1={scores['macro_f1']:.4f}, "
                f"AP={scores['average_precision']:.4f}, "
                f"Converged={converged}",
                flush=True,
            )

        print(
            f"Fold time: {time.perf_counter() - start:.2f}s",
            flush=True,
        )

    return pd.DataFrame(results)

def run_similarity_holdout(
    training_data,
    test_data,
    selected_C,
    group_by="review_text",
    random_state=67,
    max_features=5000,
    min_df=3,
    oversample_positive=True,
    batch_size=10_000,
):
    """
    Refit predefined configurations on the full training
    partition and evaluate on the held-out test partition.

    Hyperparameters must be selected before accessing
    test performance.

    Returns:
        metrics_df: dataset-wide evaluation metrics
        predictions_df: individual held-out predictions
    """

    start = time.perf_counter()

    print(
        f"Training rows: {len(training_data):,}",
        flush=True,
    )

    print(
        f"Test rows: {len(test_data):,}",
        flush=True,
    )

    # 1. fit existing text feature encoder

    print("\nFitting existing TF-IDF features...", flush=True)

    text_transformer = create_feature_transformer(
        training_data,
        TEXT_FEATURES,
        ngram_range=(1, 1),
        min_df=min_df,
        max_features=max_features,
        remove_spoilers=False,
    )

    X_train_text = csr_matrix(
        text_transformer.fit_transform(training_data)
    )

    feature_slices = {
        column: text_transformer.output_indices_.get(
            column,
            slice(0, 0),
        )
        for column in TEXT_FEATURES
    }

    print(
        "Training text matrix:",
        X_train_text.shape,
        flush=True,
    )

    # 2. fit our explicit similarity transformer

    print("\nFitting plot similarity transformer...", flush=True)

    similarity_transformer = PlotSimilarityTransformer(
        ngram_range=(1, 1),
        min_df=min_df,
        max_features=max_features,
    )

    similarity_transformer.fit(training_data)

    X_train_similarity = transform_similarity_in_batches(
        similarity_transformer,
        training_data,
        batch_size=batch_size,
    )

    print(
        "Training similarity matrix:",
        X_train_similarity.shape,
        flush=True,
    )

    # 3. generate identical oversampling indices

    y_train = training_data["is_spoiler"].to_numpy()
    y_test = test_data["is_spoiler"].to_numpy()

    if oversample_positive:

        sampled_indices = oversample_positive_indices(
            y_train,
            random_state,
        )

    else:

        sampled_indices = np.arange(len(y_train))

    y_sampled = y_train[sampled_indices]

    results = []
    all_predictions = []

    # 4. train and evaluate each configuration

    for configuration, C in selected_C.items():

        model_start = time.perf_counter()

        print(
            f"\nTraining {configuration}, C={C}",
            flush=True,
        )

        X_train = build_single_configuration(
            X_train_text,
            feature_slices,
            X_train_similarity,
            configuration,
        )

        model = create_logistic_regression(
            penalty="l2",
            C=C,
            random_state=random_state,
            max_iter=1000,
            tol=1e-3,
        )

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                ConvergenceWarning,
            )

            model.fit(
                X_train[sampled_indices],
                y_sampled,
            )

        n_features = X_train.shape[1]

        # release this configuration's training matrix
        del X_train

        # generate held-out predictions in batches

        predictions = []
        probabilities = []

        for batch_start in range(
            0,
            len(test_data),
            batch_size,
        ):

            batch = test_data.iloc[
                batch_start:batch_start + batch_size
            ]

            X_batch_text = csr_matrix(
                text_transformer.transform(batch)
            )

            X_batch_similarity = (
                similarity_transformer.transform(batch)
            )

            X_batch = build_single_configuration(
                X_batch_text,
                feature_slices,
                X_batch_similarity,
                configuration,
            )

            predictions.append(
                model.predict(X_batch)
            )

            probabilities.append(
                model.predict_proba(X_batch)[:, 1]
            )

        predictions = np.concatenate(predictions)
        probabilities = np.concatenate(probabilities)

        assert len(predictions) == len(y_test)

        # calculate metrics globally, not per batch
        scores = evaluate(
            y_test,
            predictions,
            probabilities,
        )

        scores["average_precision"] = scores.pop("pr_auc")

        results.append({
            "configuration": configuration,
            "group_by": group_by,
            "C": C,
            "n_features": n_features,
            "converged": True,
            "seconds": time.perf_counter() - model_start,
            **scores,
        })

        # save positional identifiers for error analysis
        all_predictions.append(
            pd.DataFrame({
                "configuration": configuration,
                "group_by": group_by,
                "test_row": np.arange(len(test_data)),
                "movie_id": test_data["movie_id"].to_numpy(),
                "y_true": y_test.astype(int),
                "y_pred": predictions.astype(int),
                "y_score": probabilities,
            })
        )

        print(
            f"Macro-F1={scores['macro_f1']:.4f}, "
            f"AP={scores['average_precision']:.4f}",
            flush=True,
        )

        del model

    print(
        f"\nTotal runtime: "
        f"{time.perf_counter() - start:.2f}s",
        flush=True,
    )

    return (
        pd.DataFrame(results),
        pd.concat(all_predictions, ignore_index=True),
    )