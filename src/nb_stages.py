# Stage 1 and 2
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB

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
    return MultinomialNB(alpha=alpha).fit(X, y_family)


def train_genus(X_aug, y_genus, alpha=1.0):
    """
    :param X_aug: k-mer counts + family-level features (n_samples, n_features + n_family)
    :param y_genus:
    :param alpha:
    :return: nb_genus
    """
    return MultinomialNB(alpha=alpha).fit(X_aug, y_genus)


## Inference
def predict_family_proba(X, nb_family):
    """
    Stage1 inference: get family probabilities, P_family for Stage2
    :param X: k-mer count matrix (n_samples, n_features)
    :param nb_family: fitted MultinomialNB on family labels
    :return: Probability Matrix (n_samples, n_family)
    log score -> Softmax
    """
    return nb_family.predict_proba(X)


def compute_oof_family_proba(X_train, y_family, K=5, alpha=1.0, random_state=42):
    """
    Out-of-fold family probabilities for Stage 2 training input
    Prevent data leakage
    Make sure train family column order is the same as test family column order (nb_family_full.classes_), min-N filter guarantees this.
    perdict proba gives soft predictions for family membership.
    :param X:
    :param y_family:
    :param K: fold for cross-validation
    :param alpha: Laplace smoothing parameter, 1- Strong regularization, 0.5 - RDP, 0 - No smoothing (potentially overfitting)
    :param random_state:
    :return: oof_family_proba: (n_samples, n_family)
    """
    cv = StratifiedKFold(n_splits=K, shuffle=True, random_state=random_state)
    base = MultinomialNB(alpha=alpha)
    return cross_val_predict(base, X_train, y_family, cv=cv, method='predict_proba')


def score_genus(X_aug, nb_genus):
    """
    :param X_aug: k-mer counts + family-level features (n_samples, n_features + n_family)
    :param nb_genus: fitted MultinomialNB on genus labels
    :return: log score matrix (n_samples, n_genus)
    """
    return nb_core.score_NB(X_aug, nb_genus)
