"""
GPU / count-reuse version of val_grid.py + test_eval.py (same math, same split, same folds).

  python scripts/grid_gpu.py verify                      # ~1-2 min: exact match vs sklearn on a subsample
  python scripts/grid_gpu.py val                         # full validation grid (test untouched)
  python scripts/grid_gpu.py test --flat-alpha A --hier-alpha A --hier-scale C   # one-shot test

Pipeline per cell is identical to v0:
  Flat : MultinomialNB(alpha) on 8-mer counts -> genus
  Hier : Stage1 MultinomialNB(alpha) family; Stage2 MultinomialNB(alpha) on
         [kmer ; C * P(family)] with 5-fold OOF P(family) for training
         (StratifiedKFold(5, shuffle=True, random_state=42), as v0 nb_stages).
"""
import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import PROC, RES, add_src_to_path  # noqa: E402
import fastnb as F  # noqa: E402


FLAT_ALPHAS = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
HIER_ALPHAS = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
SCALES = [None, 10, 50, 100, 500, 1500]
K_OOF, SEED = 5, 42
# Reference values (val) from v0 notes/07-08 and the sklearn run of val_grid.py
EXPECT = {("flat", 1.0): 0.7616, ("flat", 0.3): 0.9120, ("flat", 0.1): 0.9387, ("flat", 0.03): 0.9519,
          ("hier", 1.0, None): 0.7614, ("hier", 1.0, 10): 0.7622, ("hier", 1.0, 50): 0.7631,
          ("hier", 1.0, 100): 0.7616, ("hier", 1.0, 500): 0.7540, ("hier", 1.0, 1500): 0.7434}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ----------------------------------------------------------------------------- data
def load(split):
    X_tr = sp.load_npz(PROC / "X_train.npz").astype(np.float64).tocsr()
    X_ev = sp.load_npz(PROC / f"X_{split}.npz").astype(np.float64).tocsr()
    Y_tr, Y_ev = np.load(PROC / "y_train.npz"), np.load(PROC / f"y_{split}.npz")
    with open(PROC / "label_encoders.pkl", "rb") as f:
        enc = pickle.load(f)
    ng, nf = len(enc["genus"].classes_), len(enc["family"].classes_)
    g2f = np.full(ng, -1, dtype=np.int64)
    g2f[Y_tr["genus"]] = Y_tr["family"]
    assert (g2f >= 0).all()
    return dict(X_tr=X_tr, X_ev=X_ev, yg_tr=Y_tr["genus"], yf_tr=Y_tr["family"],
                yg_ev=Y_ev["genus"], yf_ev=Y_ev["family"], ng=ng, nf=nf, g2f=g2f)


# ----------------------------------------------------------------------------- core
class Engine:
    """Holds alpha-independent counts; every method below is cheap per (alpha, C)."""

    def __init__(self, D):
        self.D = D
        t = time.time()
        self.Ng, self.ng = F.class_counts(D["X_tr"], D["yg_tr"], D["ng"])       # genus  x kmer
        self.Nf, self.nf = F.class_counts(D["X_tr"], D["yf_tr"], D["nf"])       # family x kmer
        self.folds = list(StratifiedKFold(K_OOF, shuffle=True, random_state=SEED).split(D["X_tr"], D["yf_tr"]))
        self.fold_counts = [F.class_counts(D["X_tr"][te], D["yf_tr"][te], D["nf"]) for _, te in self.folds]
        self.Xev_t = F.to_torch_csr(D["X_ev"])
        self.Yg = F.onehot(D["yg_tr"], D["ng"])
        log(f"counts ready ({time.time()-t:.0f}s), device={F.DEV}")

    def _scores(self, Xt, flp, prior, extra=None):
        return F.jll(Xt, F.tt(flp), F.tt(prior), extra)

    def flat_pred(self, a):
        flp, prior = F.log_params(self.Ng, self.ng, a)
        return self._scores(self.Xev_t, flp, prior).argmax(1).cpu().numpy()

    def oof_family(self, a):
        D = self.D
        oof = np.zeros((D["X_tr"].shape[0], D["nf"]))
        for (_, te), (Nk, nk) in zip(self.folds, self.fold_counts):
            flp, prior = F.log_params(self.Nf - Nk, self.nf - nk, a)
            oof[te] = F.batched(D["X_tr"][te], lambda Xb, s: F.softmax_np(
                self._scores(F.to_torch_csr(Xb), flp, prior)))
        return oof

    def stage1_proba(self, a):
        flp, prior = F.log_params(self.Nf, self.nf, a)
        return F.softmax_np(self._scores(self.Xev_t, flp, prior))

    def hier_preds(self, a, scales, oof=None, P_ev=None):
        """Yields (C, genus predictions) for every C, sharing OOF / Stage 1 across C."""
        oof = self.oof_family(a) if oof is None else oof
        P_ev = self.stage1_proba(a) if P_ev is None else P_ev
        G = self.Yg @ oof                                   # genus x family OOF mass, alpha/C-free
        P_t = F.tt(P_ev)
        V = self.Ng.shape[1]
        for c in scales:
            s = 1.0 if c is None else float(c)
            flp, prior = F.log_params(np.hstack([self.Ng, s * G]), self.ng, a)
            extra = (s * P_t) @ F.tt(flp[:, V:]).T
            yield c, self._scores(self.Xev_t, flp[:, :V], prior, extra).argmax(1).cpu().numpy()

    def accs(self, pred):
        D = self.D
        return float((pred == D["yg_ev"]).mean()), float((D["g2f"][pred] == D["yf_ev"]).mean())


# ----------------------------------------------------------------------------- modes
def run_verify():
    """Compare against sklearn on a 30k-row training subsample (exact up to float rounding)."""
    from sklearn.model_selection import cross_val_predict
    from sklearn.naive_bayes import MultinomialNB
    add_src_to_path()
    from src import nb_core

    D = load("val")
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(D["X_tr"].shape[0], 30000, replace=False))
    D["X_tr"], D["yg_tr"], D["yf_tr"] = D["X_tr"][sub], D["yg_tr"][sub], D["yf_tr"][sub]
    D["X_ev"], D["yg_ev"], D["yf_ev"] = D["X_ev"][:3000], D["yg_ev"][:3000], D["yf_ev"][:3000]
    # keep class ids aligned with sklearn by re-encoding to classes present in the subsample
    for k, n in (("yg", "ng"), ("yf", "nf")):
        cl, D[f"{k}_tr"] = np.unique(D[f"{k}_tr"], return_inverse=True)
        D[n] = len(cl)
    E = Engine(D)
    ok = True
    for a, c in [(1.0, 50), (0.01, 50), (0.01, None)]:
        sk = MultinomialNB(alpha=a).fit(D["X_tr"], D["yf_tr"])
        flp, prior = F.log_params(E.Nf, E.nf, a)
        d_flp = np.abs(flp - sk.feature_log_prob_).max()
        d_p = np.abs(E.stage1_proba(a) - sk.predict_proba(D["X_ev"])).max()
        cv = StratifiedKFold(K_OOF, shuffle=True, random_state=SEED)
        oof_sk = cross_val_predict(MultinomialNB(alpha=a), D["X_tr"], D["yf_tr"], cv=cv, method="predict_proba")
        oof = E.oof_family(a)
        d_oof = np.abs(oof - oof_sk).max()
        # Stage 2 with v0's own code path
        X_aug = nb_core.concat_kmer_with_family(D["X_tr"], oof_sk, scale=c)
        sk2 = MultinomialNB(alpha=a).fit(X_aug, D["yg_tr"])
        P_sk = sk.predict_proba(D["X_ev"])
        pred_sk = nb_core.argmax_predict(nb_core.score_NB(nb_core.concat_kmer_with_family(D["X_ev"], P_sk, scale=c), sk2))
        (_, pred_fast), = E.hier_preds(a, [c], oof=oof, P_ev=E.stage1_proba(a))
        agree = (pred_sk == pred_fast).mean()
        flat_agree = (E.flat_pred(a) == MultinomialNB(alpha=a).fit(D["X_tr"], D["yg_tr"]).predict(D["X_ev"])).mean()
        good = d_flp < 1e-8 and d_p < 1e-6 and d_oof < 1e-6 and agree > 0.999 and flat_agree > 0.999
        ok &= good
        log(f"alpha={a} C={c}: |dflp|={d_flp:.1e} |dP|={d_p:.1e} |dOOF|={d_oof:.1e} "
            f"hier agree={agree:.4f} flat agree={flat_agree:.4f} -> {'OK' if good else 'MISMATCH'}")
    log("VERIFY PASSED" if ok else "VERIFY FAILED")
    sys.exit(0 if ok else 1)


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


def run_val():
    E = Engine(load("val"))
    flat = []
    for a in FLAT_ALPHAS:
        t = time.time(); g, f = E.accs(E.flat_pred(a))
        flat.append(dict(alpha=a, genus_acc=g, family_acc=f))
        chk = EXPECT.get(("flat", a)); note = "" if chk is None else f"  [expect {chk:.4f}: {'OK' if abs(g-chk)<6e-5 else 'CHECK'}]"
        log(f"FLAT alpha={a:<6} genus={g:.4f} family={f:.4f} ({time.time()-t:.1f}s){note}")
    write_csv(RES / "val_grid_flat_gpu.csv", flat)

    hier = []
    for a in HIER_ALPHAS:
        t = time.time()
        oof, P_ev = E.oof_family(a), E.stage1_proba(a)
        s1 = float((P_ev.argmax(1) == E.D["yf_ev"]).mean())
        log(f"HIER alpha={a}: OOF+Stage1 {time.time()-t:.1f}s, Stage1 family acc={s1:.4f}")
        for c, pred in E.hier_preds(a, SCALES, oof=oof, P_ev=P_ev):
            g, f = E.accs(pred)
            hier.append(dict(alpha=a, scale="none" if c is None else c, genus_acc=g, family_acc=f, stage1_family_acc=s1))
            chk = EXPECT.get(("hier", a, c)); note = "" if chk is None else f"  [expect {chk:.4f}: {'OK' if abs(g-chk)<6e-5 else 'CHECK'}]"
            log(f"HIER alpha={a:<6} C={str(c):<5} genus={g:.4f} family={f:.4f}{note}")
        write_csv(RES / "val_grid_hier_gpu.csv", hier)

    bf = max(flat, key=lambda r: r["genus_acc"]); bh = max(hier, key=lambda r: r["genus_acc"])
    log(f"BEST flat : alpha={bf['alpha']} genus={bf['genus_acc']:.4f}")
    log(f"BEST hier : alpha={bh['alpha']} C={bh['scale']} genus={bh['genus_acc']:.4f}")
    log("DONE  -> results in data/results/val_grid_*_gpu.csv")


def run_test(fa, ha, hc):
    from scipy.stats import binomtest
    E = Engine(load("test"))
    yg, yf, g2f = E.D["yg_ev"], E.D["yf_ev"], E.D["g2f"]
    pf = E.flat_pred(fa)
    P = E.stage1_proba(ha)
    (_, ph), = E.hier_preds(ha, [hc], P_ev=P)
    cf, ch = pf == yg, ph == yg
    b, c = int((~cf & ch).sum()), int((cf & ~ch).sum())
    diff = ch.astype(float) - cf.astype(float)
    rng = np.random.default_rng(42)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)])
    res = dict(
        n_test=int(len(yg)), note="second spend of the v0 test split; configs fixed on validation",
        flat=dict(alpha=fa, genus_acc=float(cf.mean()), family_acc=float((g2f[pf] == yf).mean())),
        hier=dict(alpha=ha, scale="none" if hc is None else hc, genus_acc=float(ch.mean()),
                  family_acc=float((g2f[ph] == yf).mean()), stage1_family_acc=float((P.argmax(1) == yf).mean())),
        genus_delta=float(diff.mean()),
        genus_delta_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        mcnemar=dict(hier_only_correct=b, flat_only_correct=c,
                     p_value=float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0),
    )
    (RES / "test_alpha_tuned_gpu.json").write_text(json.dumps(res, indent=2))
    np.savez(RES / "test_alpha_tuned_gpu_predictions.npz", flat=pf, hier=ph, true_genus=yg, true_family=yf)
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["verify", "val", "test"])
    ap.add_argument("--flat-alpha", type=float)
    ap.add_argument("--hier-alpha", type=float)
    ap.add_argument("--hier-scale", type=lambda s: None if s.lower() == "none" else float(s))
    a = ap.parse_args()
    log(f"torch {torch.__version__}, cuda={torch.cuda.is_available()}"
        + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else " -- WARNING: running on CPU"))
    if a.mode == "verify":
        run_verify()
    elif a.mode == "val":
        run_val()
    else:
        assert a.flat_alpha is not None and a.hier_alpha is not None, "--flat-alpha/--hier-alpha required"
        run_test(a.flat_alpha, a.hier_alpha, a.hier_scale)


if __name__ == "__main__":
    main()
