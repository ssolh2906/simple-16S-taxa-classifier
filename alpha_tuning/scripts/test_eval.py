"""
One-shot test evaluation for the alpha-tuned v0 pilot.

Configs are fixed from val_grid.py results BEFORE this script is run (pass them
on the command line). This is the second spend of the v0 test split; the first
was v0 notes/09 (alpha=1, C=50).

Usage:  python scripts/test_eval.py --flat-alpha A --hier-alpha A --hier-scale C
Output: data/results/test_alpha_tuned.json (+ prediction npz), McNemar + bootstrap CI
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import PROC, RES, CODE_ROOT, add_src_to_path  # noqa: E402
add_src_to_path()
from src import nb_core, nb_stages  # noqa: E402



def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def parse_scale(s):
    return None if s.lower() == "none" else float(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flat-alpha", type=float, required=True)
    ap.add_argument("--hier-alpha", type=float, required=True)
    ap.add_argument("--hier-scale", type=parse_scale, required=True)
    args = ap.parse_args()

    X_tr, X_te = sp.load_npz(PROC / "X_train.npz"), sp.load_npz(PROC / "X_test.npz")
    Y_tr, Y_te = np.load(PROC / "y_train.npz"), np.load(PROC / "y_test.npz")
    with open(PROC / "label_encoders.pkl", "rb") as f:
        n_genus = len(pickle.load(f)["genus"].classes_)
    g2f = np.full(n_genus, -1, dtype=np.int64)
    for g, fam in zip(Y_tr["genus"], Y_tr["family"]):
        g2f[g] = fam
    yg, yf = Y_te["genus"], Y_te["family"]
    log(f"test {X_te.shape}")

    # Flat
    nb = nb_stages.train_genus(X_tr, Y_tr["genus"], alpha=args.flat_alpha)
    pf = nb_core.argmax_predict(nb_core.score_NB(X_te, nb)); del nb
    log("flat done")

    # Hierarchical (same recipe as v0 notes/09, alpha shared by all stages)
    a, c = args.hier_alpha, args.hier_scale
    oof = nb_stages.compute_oof_family_proba(X_tr, Y_tr["family"], K=5, alpha=a, random_state=42)
    nb_g = nb_stages.train_genus(nb_core.concat_kmer_with_family(X_tr, oof, scale=c), Y_tr["genus"], alpha=a); del oof
    nb_f = nb_stages.train_family(X_tr, Y_tr["family"], alpha=a)
    P = nb_stages.predict_family_proba(X_te, nb_f)
    ph = nb_core.argmax_predict(nb_stages.score_genus(nb_core.concat_kmer_with_family(X_te, P, scale=c), nb_g))
    log("hier done")

    cf, ch = pf == yg, ph == yg
    b, cc = int((~cf & ch).sum()), int((cf & ~ch).sum())  # hier-only correct, flat-only correct
    mcnemar_p = binomtest(b, b + cc, 0.5).pvalue if b + cc else 1.0
    rng = np.random.default_rng(42)
    diff = ch.astype(float) - cf.astype(float)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)])

    res = dict(
        n_test=int(len(yg)),
        flat=dict(alpha=args.flat_alpha, genus_acc=float(cf.mean()), family_acc=float((g2f[pf] == yf).mean())),
        hier=dict(alpha=a, scale="none" if c is None else c, genus_acc=float(ch.mean()),
                  family_acc=float((g2f[ph] == yf).mean()),
                  stage1_family_acc=float((nb_f.classes_[P.argmax(1)] == yf).mean())),
        genus_delta=float(diff.mean()),
        genus_delta_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        mcnemar=dict(hier_only_correct=b, flat_only_correct=cc, p_value=float(mcnemar_p)),
    )
    (RES / "test_alpha_tuned.json").write_text(json.dumps(res, indent=2))
    np.savez(RES / "test_alpha_tuned_predictions.npz", flat=pf, hier=ph, true_genus=yg, true_family=yf)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
