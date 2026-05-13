"""
Top level orchestration
Stage 1: Family Classification, soft results
Stage 2: Genus Classification, use k-mer + family-level features(from Stage 1)

n_features: number of k-mers
"""
from src import nb_stages, nb_core


# Top level functions
def fit_hierarchical_nb(X_train, y_family, y_genus, K=5, random_state=42, scale=None):
    """
    :param X_train: k-mer count matrix (n_samples, n_features)
    :param y_family: family labels (n_samples,)
    :param y_genus: genus labels (n_samples,)
    :param K: fold for cross-validation
    :param random_state:
    :return: nb_family_full, nb_genus

    Note: Column order of P_family follows the order of classes in nb_family_full.classes_
    """
    # OOF family probabilities for Stage 2 training input
    oof_family_proba = nb_stages.compute_oof_family_proba(X_train, y_family, K=K, alpha=1.0, random_state=random_state)

    # Build stage 2 input
    X_aug_train = nb_core.concat_kmer_with_family(X_train, oof_family_proba, scale=scale)

    # Train Stage 2
    nb_genus = nb_stages.train_genus(X_aug_train, y_genus, alpha=1.0)

    # Train Stage 1 on full data for test inference
    nb_family_full = nb_stages.train_family(X_train, y_family, alpha=1.0)

    return nb_family_full, nb_genus


def predict_hierarchical_nb(X_test, nb_family_full, nb_genus, scale=None):
    """
    Predict genus for X_test using hierarchical NB.
    :param X_test: k-mer count matrix (n_samples, n_features)
    :param nb_family_full: fitted MultinomialNB on family labels
    :param nb_genus: fitted MultinomialNB on genus labels
    :return: y_genus_pred, p_family : predicted genus labels (n_samples,), genus log scores (n_samples, n_genus), predicted family probabilities (n_samples, n_family)
    """
    P_family = nb_stages.predict_family_proba(X_test, nb_family_full)
    X_aug_test = nb_core.concat_kmer_with_family(X_test, P_family, scale=scale)
    scores = nb_stages.score_genus(X_aug_test, nb_genus)
    y_genus_pred = nb_core.argmax_predict(scores)
    return y_genus_pred, scores, P_family
