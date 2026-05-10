# Stage 1 and 2
import nb_core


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
    pass


## Inference
def predict_family_proba(X, nb_family):
    """
    :param X: k-mer count matrix (n_samples, n_features)
    :param nb_family: fitted MultinomialNB on family labels
    :return: Probability Matrix (n_samples, n_family)
    log score -> Softmax
    """
    pass


def compute_oof_family_proba(X_train, y_family, K=5, alpha=1.0):
    """
    :param X:
    :param y_family:
    :param K: fold for cross-validation
    :param alpha: Laplace smoothing parameter, 1- Strong regularization, 0.5 - RDP, 0 - No smoothing (potentially overfitting)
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
