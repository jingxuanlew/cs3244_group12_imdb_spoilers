"""Explicit review-to-plot similarity features for RQ2."""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted


class PlotSimilarityTransformer(BaseEstimator, TransformerMixin):
    """
    Generate lexical similarity features between reviews
    and their associated movie plots.

    The shared TF-IDF representation is fitted exclusively
    on the training partition.
    """

    FEATURE_NAMES = (
        "review_plot_summary_similarity",
        "review_plot_synopsis_similarity",
        "has_plot_summary",
        "has_plot_synopsis",
    )

    REQUIRED_COLUMNS = (
        "movie_id",
        "review_text",
        "plot_summary",
        "plot_synopsis",
    )

    def __init__(
        self,
        ngram_range=(1, 1),
        min_df=3,
        max_features=5000,
    ):
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_features = max_features

    def _validate_columns(self, X):
        """Ensure the required input columns exist."""

        missing = set(self.REQUIRED_COLUMNS) - set(X.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

    @staticmethod
    def _clean_text(series):
        """Replace missing text with empty strings."""

        return series.fillna("").astype(str)

    @staticmethod
    def _rowwise_similarity(X_a, X_b):
        """Calculate cosine similarity for aligned L2-normalised rows."""

        scores = X_a.multiply(X_b).sum(axis=1)

        return np.clip(
            np.asarray(scores).ravel(),
            0.0,
            1.0
        )

    def fit(self, X, y=None):
        """Learn a shared TF-IDF representation."""

        self._validate_columns(X)

        # include each movie's plot descriptions once
        unique_movies = X.drop_duplicates(
            subset="movie_id"
        )

        corpus = pd.concat(
            [
                X["review_text"],
                unique_movies["plot_summary"],
                unique_movies["plot_synopsis"],
            ],
            ignore_index=True
        )

        corpus = self._clean_text(corpus)

        # exclude empty documents from vocabulary fitting
        corpus = corpus[corpus.str.strip().ne("")]

        self.vectorizer_ = TfidfVectorizer(
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_features=self.max_features,
            norm="l2",
        )

        self.vectorizer_.fit(corpus)

        return self

    def transform(self, X):
        """Generate similarity and availability features."""

        check_is_fitted(self, "vectorizer_")
        self._validate_columns(X)

        reviews = self._clean_text(X["review_text"])
        summaries = self._clean_text(X["plot_summary"])
        synopses = self._clean_text(X["plot_synopsis"])

        # all text fields share the same fitted vocabulary
        X_review = self.vectorizer_.transform(reviews)
        X_summary = self.vectorizer_.transform(summaries)
        X_synopsis = self.vectorizer_.transform(synopses)

        # compare each review against its corresponding plot
        summary_similarity = self._rowwise_similarity(
            X_review,
            X_summary
        )

        synopsis_similarity = self._rowwise_similarity(
            X_review,
            X_synopsis
        )

        # distinguish missing plots from zero lexical overlap
        has_summary = summaries.str.strip().ne("").astype(int)
        has_synopsis = synopses.str.strip().ne("").astype(int)

        return np.column_stack(
            [
                summary_similarity,
                synopsis_similarity,
                has_summary.to_numpy(),
                has_synopsis.to_numpy(),
            ]
        )

    def get_feature_names_out(self, input_features=None):
        """Return the names of the generated features."""

        return np.asarray(self.FEATURE_NAMES, dtype=object)