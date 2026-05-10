"""
Stage 1: Family Classification, soft results
Stage 2: Genus Classification, use k-mer + family-level features(from Stage 1)

n_features: number of k-mers
"""


# Top level functions
def fit_hierarchical_nb(X_train, y_family, y_genus, K=5):
    """
    :param X_train: k-mer count matrix (n_samples, n_features)
    :param y_family: family labels (n_samples,)
    :param y_genus: genus labels (n_samples,)
    :param K: fold for cross-validation
    :return: nb_family_full, nb_genus

    Note: Column order of P_family follows the order of classes in nb_family_full.classes_
    """
    pass


def predict_hierarchical_nb(X_test, nb_family_full, nb_genus):
    """
    :param X_test: k-mer count matrix (n_samples, n_features)
    :param nb_family_full: fitted MultinomialNB on family labels
    :param nb_genus: fitted MultinomialNB on genus labels
    :return: y_genus_pred, p_family : predicted genus labels (n_samples,), predicted family probabilities (n_samples, n_family)
    """
    pass

