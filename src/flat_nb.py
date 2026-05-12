"""
Flat Naive Bayes classifier
Baseline
Some function are same as scikit learn method, but we use nb_stages to keep the same interface and compare with hierarchical NB.
"""
from src import nb_stages, nb_core


def fit_flat_nb(X_train, y_genus, alpha=1.0):
    """
    Fit a MultinomialNB on genus labels using k-mer counts only.
    :param X_train: k-mer count matrix (n_samples, n_features)
    :param y_genus: genus labels (n_samples,)
    :param alpha: Laplace smoothing parameter
    :return: fitted MultinomialNB model
    """
    return nb_stages.train_genus(X_train, y_genus, alpha=alpha)


def predict_flat_nb(X_test, nb_genus):
    """
    Predict genus labels for X_test using flat NB, MultinomialNB model.
    :param X_test: k-mer count matrix (n_samples, n_features)
    :param nb_genus: fitted MultinomialNB model on genus labels
    :return: predicted genus labels (n_samples,), genus log scores (n_samples, n_genus)
    """
    scores = nb_core.score_NB(X_test, nb_genus)
    y_genus_pred = nb_core.argmax_predict(scores)

    return y_genus_pred, scores
