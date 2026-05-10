# Building blocks for nb_stages > pipelines
## Some functions are cross-rank. classes can be genus or family, features can be k-mer or augmented features.

def score_NB(X, nb):
    """
    :param X: feature matrix (n_samples, n_features), can be k-mer or augmented features
    :param nb: fitted MultinomialNB
    :return: log score matrix (n_samples, n_classes), classes can be genus or family
    """
    pass


def concat_kmer_with_family(X_kmer, P_family):
    """
    :param X_kmer: k-mer count matrix (n_samples, n_features)
    :param P_family: family-level features (n_samples, n_family)
    :return: X_aug: augmented feature matrix (n_samples, n_features + n_family)
    """
    pass


def argmax_predict(scores):
    """
    :param scores: log score matrix (n_samples, n_classes)
    :return: predicted labels (n_samples,)
    """
    pass
