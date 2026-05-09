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
    """
    pass


def predict_hierarchical_nb(X_test, nb_family_full, nb_genus):
    """
    :param X_test: k-mer count matrix (n_samples, n_features)
    :param nb_family_full: fitted MultinomialNB on family labels
    :param nb_genus: fitted MultinomialNB on genus labels
    :return: y_genus_pred: predicted genus labels (n_samples,)
    """
    pass


# Stage-level functions
## Training
def train_family(X, y_family, alpha=1.0):
    """
    :param X:
    :param y_family:
    :param alpha: Laplace smoothing parameter
    :return: nb_family
    """
    pass


def train_genus(X_aug, y_genus, alpha=1.0):
    """
    :param X_aug: k-mer counts + family-level features (n_samples, n_features + n_family)
    :param y_genus:
    :param alpha:
    :return: nb_genus
    """


## Inference
def predict_family_proba(X, nb_family):
    """
    :param X: k-mer count matrix (n_samples, n_features)
    :param nb_family: fitted MultinomialNB on family labels
    :return: Probability Matrix (n_samples, n_family)
    log score -> Softmax
    """
    pass


def compute_oof_family_proba(X_train, y_family, K=5):
    """
    :param X:
    :param y_family:
    :param K: fold for cross-validation
    :return: oof_family_proba: (n_samples, n_family)
    """
    pass


def score_genus(X_aug, nb_genus):
    """
    :param X_aug: k-mer counts + family-level features (n_samples, n_features + n_family)
    :param nb_genus: fitted MultinomialNB on genus labels
    :return: log score matrix (n_samples, n_genus)
    """
    pass


# Building blocks
## Some functions are cross-rank. classes can be genus or family, features can be k-mer or augmented features.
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


def socre_NB(X, nb):
    """
    :param X: feature matrix (n_samples, n_features), can be k-mer or augmented features
    :param nb: fitted MultinomialNB
    :return: log score matrix (n_samples, n_classes), classes can be genus or family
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
