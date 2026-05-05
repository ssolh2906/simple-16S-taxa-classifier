"""
nb_scoring.py — Flat NB and Hierarchical NB scoring for 16S rRNA genus classification.

Flat NB:         score(g) = likelihood + log P(g)
Hierarchical NB: score(g) = likelihood + log P(g|f_g) + log P(f_g|x)
"""

import numpy as np


def get_score_hierarchical_NB(X, nb_genus, nb_family,
                              log_p_genus_given_family: np.ndarray,
                              genus_to_family_idx: np.ndarray) -> np.ndarray:
    """Hierarchical NB scoring.

    score(g) = log P(x | g) + log P(g | f_g) + log P(f_g | x)

    The likelihood term is identical to get_score_NB; only the prior differs.

    Parameters
    ----------
    X : scipy sparse matrix, shape (n_samples, n_features)
    nb_genus : fitted MultinomialNB on genus labels
        .feature_log_prob_ : (n_genus, n_features)
    nb_family : fitted MultinomialNB on family labels
        used to compute log P(f_g | x) via predict_log_proba
    log_p_genus_given_family : (n_genus,) — output of compute_log_p_genus_given_family
    genus_to_family_idx : (n_genus,) int array — genus index → family index mapping

    Returns
    -------
    scores : (n_samples, n_genus) float array
    """
    likelihood = X @ nb_genus.feature_log_prob_.T  # (n_samples, n_genus)

    log_p_family_given_x = nb_family.predict_log_proba(X)  # (n_samples, n_family)
    log_p_fg_given_x = log_p_family_given_x[:, genus_to_family_idx]  # (n_samples, n_genus)

    return likelihood + log_p_genus_given_family + log_p_fg_given_x


def get_score_NB(X, nb_genus) -> np.ndarray:
    """Flat NB scoring.

    score(g) = log P(x | g) + log P(g)

    Parameters
    ----------
    X : scipy sparse matrix, shape (n_samples, n_features)
    nb_genus : fitted MultinomialNB on genus labels
        .feature_log_prob_ : (n_genus, n_features)
        .class_log_prior_  : (n_genus,)

    Returns
    -------
    scores : (n_samples, n_genus) float array
    """
    likelihood = X @ nb_genus.feature_log_prob_.T  # (n_samples, n_genus)
    return likelihood + nb_genus.class_log_prior_  # broadcast (n_genus,)


def compute_log_p_genus_given_family(y_genus: np.ndarray, y_family: np.ndarray,
                                     n_genus: int, n_family: int) -> np.ndarray:
    """Compute log P(g | f_g) from training labels.

    Uses Laplace smoothing (alpha=1) to avoid log(0).

    Parameters
    ----------
    y_genus : (n_samples,) int array — encoded genus labels
    y_family : (n_samples,) int array — encoded family labels
    n_genus : total number of genus classes
    n_family : total number of family classes

    Returns
    -------
    log_p_genus_given_family : (n_genus,) float array
        log P(g | f_g) for each genus g, where f_g is the family of g.
    """
    # Count co-occurrences: how many training samples belong to (genus g, family f)
    # Shape: (n_family, n_genus)
    counts = np.zeros((n_family, n_genus), dtype=np.float64)
    np.add.at(counts, (y_family, y_genus), 1)

    # Laplace-smoothed P(g | f): counts[f, g] / sum_g counts[f, g]
    family_totals = counts.sum(axis=1, keepdims=True) + n_genus  # (n_family, 1)
    log_p_matrix = np.log((counts + 1.0) / family_totals)  # (n_family, n_genus)

    # For each genus g, its family f_g is unique — pick that row
    # Build genus -> family mapping from training data (majority vote, but should be 1-to-1)
    genus_to_family = np.argmax(
        np.bincount(y_genus * n_family + y_family, minlength=n_genus * n_family)
        .reshape(n_genus, n_family),
        axis=1,
    )  # (n_genus,)

    log_p_genus_given_family = log_p_matrix[genus_to_family, np.arange(n_genus)]
    return log_p_genus_given_family


def predict(scores: np.ndarray) -> np.ndarray:
    """Return class index with highest score for each sample.

    Parameters
    ----------
    scores : (n_samples, n_classes) float array

    Returns
    -------
    predictions : (n_samples,) int array
    """
    return np.argmax(scores, axis=1)
