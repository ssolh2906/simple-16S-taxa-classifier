"""
Validation-only grid for the v0 pilot with tuned Laplace smoothing.

v0 used MultinomialNB(alpha=1.0) everywhere. Here we sweep alpha for
  (a) Flat NB                      : alpha
  (b) Hierarchical NB (v0 cascade) : alpha (shared by Stage 1, OOF and Stage 2) x scale C
on the SAME split / features as v0 (data/processed copied from the original
v0 folder). The test split is NOT touched here.

Sanity check: alpha=1, C=50 must reproduce v0 (val genus 76.31%, flat 76.16%).

Usage:  python scripts/val_grid.py
Output: data/results/val_grid_flat.csv, data/results/val_grid_hier.csv, logs to stdout
"""
import csv
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import PROC, RES, CODE_ROOT, add_src_to_path  # noqa: E402
add_src_to_path()
from src import nb_core, nb_stages  # noqa: E402


FLAT_ALPHAS = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
HIER_ALPHAS = [1.0, 0.1, 0.03, 0.01, 0.003]
SCALES = [None, 10, 50, 100, 500, 1500]
K_OOF, SEED = 5, 42


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load():
    X_tr = sp.load_npz(PROC / "X_train.npz")
    X_va = sp.load_npz(PROC / "X_val.npz")
    Y_tr, Y_va = np.load(PROC / "y_train.npz"), np.load(PROC / "y_val.npz")
    with open(PROC / "label_encoders.pkl", "rb") as f:
        enc = pickle.load(f)
    n_genus = len(enc["genus"].classes_)
    g2f = np.full(n_genus, -1, dtype=np.int64)
    for g, fam in zip(Y_tr["genus"], Y_tr["family"]):
        g2f[g] = fam
    assert (g2f >= 0).all()
    return X_tr, X_va, Y_tr, Y_va, g2f


def accs(pred_g, y_g, y_f, g2f):
    return float((pred_g == y_g).mean()), float((g2f[pred_g] == y_f).mean())


def main():
    X_tr, X_va, Y_tr, Y_va, g2f = load()
    log(f"train {X_tr.shape}, val {X_va.shape}")

    # ---- (a) Flat NB ----
    flat_rows = []
    for a in FLAT_ALPHAS:
        t = time.time()
        nb = nb_stages.train_genus(X_tr, Y_tr["genus"], alpha=a)
        pred = nb_core.argmax_predict(nb_core.score_NB(X_va, nb))
        g, f = accs(pred, Y_va["genus"], Y_va["family"], g2f)
        flat_rows.append(dict(alpha=a, genus_acc=g, family_acc=f))
        log(f"FLAT alpha={a:<6} genus={g:.4f} family={f:.4f} ({time.time()-t:.0f}s)")
        del nb
    with open(RES / "val_grid_flat.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=flat_rows[0].keys()); w.writeheader(); w.writerows(flat_rows)

    # ---- (b) Hierarchical NB ----
    hier_rows = []
    out = RES / "val_grid_hier.csv"
    for a in HIER_ALPHAS:
        t = time.time()
        oof = nb_stages.compute_oof_family_proba(X_tr, Y_tr["family"], K=K_OOF, alpha=a, random_state=SEED)
        nb_fam = nb_stages.train_family(X_tr, Y_tr["family"], alpha=a)
        P_va = nb_stages.predict_family_proba(X_va, nb_fam)
        stage1_acc = float((nb_fam.classes_[P_va.argmax(1)] == Y_va["family"]).mean())
        log(f"HIER alpha={a}: OOF + Stage1 done ({time.time()-t:.0f}s), Stage1 val family acc={stage1_acc:.4f}")
        for c in SCALES:
            t = time.time()
            nb_g = nb_stages.train_genus(nb_core.concat_kmer_with_family(X_tr, oof, scale=c), Y_tr["genus"], alpha=a)
            pred = nb_core.argmax_predict(nb_stages.score_genus(nb_core.concat_kmer_with_family(X_va, P_va, scale=c), nb_g))
            g, f = accs(pred, Y_va["genus"], Y_va["family"], g2f)
            hier_rows.append(dict(alpha=a, scale="none" if c is None else c, genus_acc=g, family_acc=f,
                                  stage1_family_acc=stage1_acc))
            log(f"HIER alpha={a:<6} C={str(c):<5} genus={g:.4f} family={f:.4f} ({time.time()-t:.0f}s)")
            del nb_g
            with open(out, "w", newline="") as fh:  # rewrite after every cell so partial results survive
                w = csv.DictWriter(fh, fieldnames=hier_rows[0].keys()); w.writeheader(); w.writerows(hier_rows)
        del oof, nb_fam, P_va
    log("DONE")


if __name__ == "__main__":
    main()
