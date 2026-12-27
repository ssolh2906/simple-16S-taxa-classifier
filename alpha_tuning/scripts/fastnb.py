"""
Fast, exact re-implementation of sklearn MultinomialNB for alpha / scale grids.

Why: in MultinomialNB, alpha only enters AFTER counting:
    feature_log_prob[c, j] = log(N[c, j] + alpha) - log(sum_j N[c, j] + alpha * V)
    class_log_prior[c]     = log(n_c) - log(n)
so the expensive part (per-class k-mer counts N) is computed ONCE and every
(alpha, C) cell only re-normalizes. The 5-fold OOF reuses the same trick:
fold-train counts = total counts - held-out-fold counts.
Scoring (sparse X @ dense log-theta^T) runs on the GPU in float64.

Matches sklearn 1.8/1.9 MultinomialNB(alpha=a, fit_prior=True, force_alpha=True)
and v0's nb_core.score_NB / predict_proba. Verify with:  python scripts/val_grid_gpu.py --verify
"""
import numpy as np
import scipy.sparse as sp
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.float64


def onehot(y, n_classes):
    """(n_classes, n_samples) sparse indicator, so onehot @ X = per-class sums."""
    n = len(y)
    return sp.csr_matrix((np.ones(n), (y, np.arange(n))), shape=(n_classes, n))


def class_counts(X, y, n_classes):
    """Per-class feature sums (dense, float64) and per-class sample counts."""
    Y = onehot(y, n_classes)
    N = np.asarray((Y @ X).todense(), dtype=np.float64) if sp.issparse(X) else Y @ np.asarray(X, np.float64)
    return N, np.bincount(y, minlength=n_classes).astype(np.float64)


def log_params(N, n_c, alpha):
    """sklearn's feature_log_prob_ and class_log_prior_ (classes with n_c=0 get -inf prior)."""
    Ns = N + alpha
    flp = np.log(Ns) - np.log(Ns.sum(axis=1, keepdims=True))
    with np.errstate(divide="ignore"):
        prior = np.log(n_c) - np.log(n_c.sum())
    return flp, prior


def to_torch_csr(X):
    X = X.tocsr()
    return torch.sparse_csr_tensor(
        torch.from_numpy(X.indptr.astype(np.int64)), torch.from_numpy(X.indices.astype(np.int64)),
        torch.from_numpy(X.data.astype(np.float64)), size=X.shape, dtype=DT, device=DEV)


def jll(Xt, flp_t, prior_t, extra=None):
    """Joint log-likelihood X @ flp^T + prior (+ optional dense extra term). Returns torch (n, C)."""
    out = torch.sparse.mm(Xt, flp_t.T.contiguous()) if Xt.layout == torch.sparse_csr else Xt @ flp_t.T
    out = out + prior_t
    return out if extra is None else out + extra


def tt(a):
    return torch.as_tensor(a, dtype=DT, device=DEV)


def softmax_np(j):
    return torch.softmax(j, dim=1).cpu().numpy()


def batched(Xt_rows, fn, bs=20000):
    """Run fn on row-batches of a scipy CSR matrix (to bound GPU memory); concatenates numpy results."""
    outs = []
    for s in range(0, Xt_rows.shape[0], bs):
        outs.append(fn(Xt_rows[s:s + bs], s))
    return np.concatenate(outs, axis=0)
