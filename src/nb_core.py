# Building blocks for nb_stages > pipelines
## Some functions are cross-rank. classes can be genus or family, features can be k-mer or augmented features.

def socre_NB(X, nb):
    """
    :param X: feature matrix (n_samples, n_features), can be k-mer or augmented features
    :param nb: fitted MultinomialNB
    :return: log score matrix (n_samples, n_classes), classes can be genus or family
    """
    pass


def split_folds(N, K, stratify_labels):
    """
    :param N: number of samples
    :param K: number of folds
    :param stratify_labels: labels to stratify on (n_samples,)
    :return: list[(train_idx, val_idx)], list of (train_idx, val_idx) for each fold
    """
    pass


def concat_kmer_with_family(X_kmer, P_family):
    """
    :param X_kmer: k-mer count matrix (n_samples, n_features)
    :param P_family: family-level features (n_samples, n_family)
    :return: X_aug: augmented feature matrix (n_samples, n_features + n_family)
    """
    pass


def softmax(log_scores, by_row=True):
    """
    :param log_scores: log score matrix (n_samples, n_classes)
    :param by_row: Softmax by row (True). In this usage, col means nothing.
    :return: probability matrix (n_samples, n_classes)
    """
    axis = 1 if by_row else 0
    pass


def argmax_predict(scores):
    """
    :param scores: log score matrix (n_samples, n_classes)
    :return: predicted labels (n_samples,)
    """
    pass
