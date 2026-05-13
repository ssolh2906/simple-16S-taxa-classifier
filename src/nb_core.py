"""
Building blocks for nb_stages > pipelines
Some functions are cross-rank. classes can be genus or family, features can be k-mer or augmented features.
"""
import numpy as np
# hstack: column-wise concatenation of sparse matrices (n_samples preserved).
# csr_matrix: Compressed Sparse Row — efficient for row access and matmul.
# CAUTION: csr is read-optimized; do not modify entries in-place — rebuild instead.
from scipy.sparse import hstack, csr_matrix


def score_NB(X, nb):
    """
    Compute log score: log P(x|c) + log P(c)
    :param X: feature matrix (n_samples, n_features), can be k-mer or augmented features
    :param nb: fitted MultinomialNB
    :return: log score matrix (n_samples, n_classes), classes can be genus or family
    """
    log_likelihood = X @ nb.feature_log_prob_.T  # (n_samples, n_classes)
    log_prior = nb.class_log_prior_  # (n_classes,)
    return log_likelihood + log_prior  # (n_samples, n_classes), Broadcast over samples


def concat_kmer_with_family(X_kmer, P_family, scale = None):
    """
    Concat box in the flowchart
    [kmer counts] + [Probs of family membership]
    e.g. row_n : [0,1,1, ... ] + [0.01, 0.8, 0.03... ]
    :param X_kmer: k-mer count matrix (n_samples, n_features), sparse
    :param P_family: family probability matrix (n_samples, n_family), dense
    :return: X_aug: augmented feature matrix (n_samples, n_features + n_family)
    """
    if scale is None:
        P_scaled = P_family
    elif scale == "kmer_sum":
        kmer_sum = np.asarray(X_kmer.sum(axis=1)).flatten()
        P_scaled = P_family * kmer_sum[:,None]
    else:
        P_scaled = P_family * float(scale)

    return hstack([X_kmer, csr_matrix(P_scaled)], format='csr')


def argmax_predict(scores):
    """
    Pick class index with the highest log score per sample
    Get labels by nb.classes_[index] if needed
    :param scores: log score matrix (n_samples, n_classes)
    :return: predicted class indices (n_samples,), int array
    """
    return np.argmax(scores, axis=1)
