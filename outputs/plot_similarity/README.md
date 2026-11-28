# Supplementary RQ2 Experiment: Explicit Review-to-Plot Similarity

## Motivation

Spoiler detection involves distinguishing reviews that reveal significant narrative events from reviews that simply discuss or evaluate a movie.

Our existing feature representations encode review text and movie plot descriptions independently. We investigated whether explicitly measuring the relationship between these texts could provide additional predictive information.

The hypothesis was that spoiler reviews might exhibit greater lexical overlap with their associated movie plots because they describe actual narrative events.

## Implementation

A reusable TF-IDF cosine similarity transformer was developed to calculate two additional features:

- Review-to-plot-summary similarity.
- Review-to-plot-synopsis similarity.

Plot availability indicators were included to distinguish missing plot information from low lexical overlap.

The experiment reuses the project's existing data preparation, grouped cross-validation, TF-IDF, Logistic Regression, oversampling and evaluation infrastructure without replacing the primary classifier implementations.

## Experimental Design

Four feature configurations were evaluated:

| Configuration | Input Features |
|---|---|
| A | Review text and review summary |
| B | Review features and independent plot TF-IDF |
| C | Review features and explicit cosine similarity |
| D | Review features, independent plot TF-IDF and cosine similarity |

Availability indicators were held constant across all configurations.

Development experiments used 10,000 training reviews, five-fold grouped cross-validation, two grouping strategies and two regularisation strengths (C = 0.1 and C = 1.0).

Selected configurations were subsequently refitted on the complete review-text-grouped training partition and evaluated on the held-out test partition.

## Results

| Configuration | Development CV Macro-F1 | Held-Out Macro-F1 |
|---|---:|---:|
| A | 0.6307 | 0.6651 |
| B | 0.6316 | 0.6752 |
| C | 0.6359 | 0.6484 |
| D | 0.6342 | 0.6534 |

Explicit cosine similarity showed modest improvements during development, but these gains did not transfer to full-data held-out evaluation.

Independent plot concatenation achieved the highest held-out macro-F1 among the tested configurations.

## Error Diagnostics and Interpretation

Comparing Configuration C with Configuration A, explicit similarity corrected 6,031 predictions but introduced 7,967 new errors, resulting in a net increase of 1,936 errors.

The deterioration was primarily associated with additional false positives.

A plausible explanation is that lexical overlap measures plot relevance rather than the significance of a narrative revelation. Reviews discussing characters, settings and premises may resemble plot descriptions without revealing important events.

Whole-document similarity may also dilute the contribution of a single revealing sentence within a longer review.

These explanations are limitations of the representation rather than established causal mechanisms.

## Reproduction

Complete the project's standard dataset preparation and splitting steps first, then run:

1. `notebooks/11_plot_similarity.ipynb`
2. `notebooks/12_plot_similarity_error_analysis.ipynb`

Supporting modules:

- `src/plot_similarity.py`
- `src/plot_similarity_experiment.py`
- `src/plot_similarity_error_analysis.py`

Experimental metrics and prediction diagnostics are stored in `outputs/plot_similarity/`.

## Scope and Limitations

This is a supplementary RQ2 investigation. Hyperparameters were selected using development CV rather than full-training CV retuning.

Full-data movie-disjoint evaluation was not performed in this experiment.

The results are specific to the tested Logistic Regression configurations and do not establish that cosine similarity is unsuitable for every classifier or representation.

The experiment is retained for reproducibility and to document an alternative approach considered during the project. It is not required by the primary classifier pipelines.