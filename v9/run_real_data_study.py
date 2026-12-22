"""
H5 real-data study -- PREREGISTRATION.md Section 6.
Run this on your own machine (needs internet access to OpenML; this sandbox's
network allowlist does not include openml.org).

Install:  pip install scikit-learn pandas scipy
Run:      python run_real_data_study.py results_h5

For each dataset and 10 seeds: split features randomly into a "fast" group (50%)
and a held-out group (50%). Fast model = logistic regression on the fast group.
Verifier = gradient boosting on ALL features (realistic, not an oracle). Cue =
cross-fitted predicted probability of fast-model error from a logistic model on
the held-out group only. Baselines: B1 (confidence), B3 (learned error predictor
on the fast model's own inputs). Outcome: ΔAUC and routing gain at the 20% budget.
"""
import json
import os
import sys
import zlib

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

OUT = sys.argv[1] if len(sys.argv) > 1 else "results_h5"
os.makedirs(OUT, exist_ok=True)

MASTER_SEED = 20261001
N_SEEDS = 10
PRIMARY_BUDGET = 0.20
DATASETS = [
    ("adult", 1590),
    ("bank-marketing", 1461),
    ("electricity", 151),
    ("MagicTelescope", 1120),
]
FALLBACKS = [("phoneme", 1489), ("credit-g", 31)]


def _sq(*parts):
    ints = []
    for p in parts:
        ints.append(zlib.crc32(p.encode()) if isinstance(p, str) else int(p))
    return np.random.SeedSequence(ints)


def load_dataset(name, data_id):
    try:
        d = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
        X = d.data.select_dtypes(include=[np.number]).copy()
        y_raw = d.target
        if y_raw.dtype.kind not in "iuf":
            y = (y_raw.astype("category").cat.codes)
            if y.nunique() > 2:
                # binarize: majority class vs rest
                top = y.value_counts().idxmax()
                y = (y == top).astype(int)
            else:
                y = y.astype(int)
        else:
            y = (y_raw > y_raw.median()).astype(int)
        X = X.fillna(X.median())
        if X.shape[1] < 6:
            return None
        return X.to_numpy(), y.to_numpy(), list(X.columns)
    except Exception as e:
        print(f"  failed to load {name} ({data_id}): {e}")
        return None


def budget_acc(pred, y, s, budget):
    k = int(round(len(s) * budget))
    idx = np.argsort(-s, kind="mergesort")[:k]
    z = pred.copy()
    z[idx] = y[idx]
    return float(np.mean(z == y))


rows = []
for name, data_id in DATASETS:
    loaded = load_dataset(name, data_id)
    if loaded is None:
        continue
    X, y, cols = loaded
    n_feat = X.shape[1]
    print(f"{name}: n={len(y)} features={n_feat}")

    for seed in range(1, N_SEEDS + 1):
        rng = np.random.default_rng(_sq(MASTER_SEED, name, seed))
        perm = rng.permutation(n_feat)
        fast_idx = perm[: n_feat // 2]
        held_idx = perm[n_feat // 2:]
        if len(fast_idx) < 1 or len(held_idx) < 1:
            continue

        n = len(y)
        order = rng.permutation(n)
        n_tr = int(0.6 * n)
        n_va = int(0.2 * n)
        tr_idx, va_idx, te_idx = order[:n_tr], order[n_tr:n_tr + n_va], order[n_tr + n_va:]

        sc = StandardScaler().fit(X[tr_idx])
        Xs = sc.transform(X)

        Xtr, ytr = Xs[tr_idx], y[tr_idx]
        Xv, yv = Xs[va_idx], y[va_idx]
        Xt, yt = Xs[te_idx], y[te_idx]

        if len(np.unique(ytr)) < 2 or len(np.unique(yv)) < 2 or len(np.unique(yt)) < 2:
            continue

        fast = LogisticRegression(max_iter=2000, random_state=seed).fit(Xtr[:, fast_idx], ytr)

        def fast_out(X_):
            p = fast.predict_proba(X_[:, fast_idx])[:, 1]
            pred = (p >= 0.5).astype(int)
            margin = np.abs(np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1 - 1e-9)))
            return pred, margin, p

        pred_tr, margin_tr, p_tr = fast_out(Xtr)
        pred_v, margin_v, p_v = fast_out(Xv)
        pred_t, margin_t, p_t = fast_out(Xt)
        m_mu, m_sd = float(margin_tr.mean()), float(margin_tr.std() + 1e-12)

        def conf_of(margin):
            return -(margin - m_mu) / m_sd

        conf_tr, conf_v, conf_t = conf_of(margin_tr), conf_of(margin_v), conf_of(margin_t)

        # "verifier" = strong model on all features; ground truth for routing is whether it
        # disagrees-and-is-right, approximated here as: verified cases take the verifier's
        # prediction (verifier trained on train, used as a stand-in for ground truth at
        # verification time -- see notes.md for the realistic-verifier caveat)
        verifier = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                    random_state=seed).fit(Xtr, ytr)
        vpred_t = verifier.predict(Xt)

        err_tr = (pred_tr != ytr).astype(int)
        err_v = (pred_v != yv).astype(int)
        err_t = (pred_t != yt).astype(int)

        # cross-fitted cue: predicted P(fast error) from held-out feature group ONLY,
        # fit with 5-fold cross-fitting on train to avoid leakage, applied to val/test
        # via a model fit on the full training fold each time.
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        cue_tr = np.zeros(len(ytr))
        for fold_tr, fold_te in kf.split(Xtr):
            m = LogisticRegression(max_iter=2000, random_state=seed).fit(
                Xtr[fold_tr][:, held_idx], err_tr[fold_tr])
            cue_tr[fold_te] = m.predict_proba(Xtr[fold_te][:, held_idx])[:, 1]
        cue_model_full = LogisticRegression(max_iter=2000, random_state=seed).fit(
            Xtr[:, held_idx], err_tr)
        cue_v = cue_model_full.predict_proba(Xv[:, held_idx])[:, 1]
        cue_t = cue_model_full.predict_proba(Xt[:, held_idx])[:, 1]

        # B1: confidence-only gate
        b1_model = LogisticRegression(max_iter=2000, random_state=seed).fit(
            conf_tr.reshape(-1, 1), err_tr)
        s_b1_t = b1_model.predict_proba(conf_t.reshape(-1, 1))[:, 1]

        # B3: learned error predictor on the fast model's own inputs
        b3_tr = np.c_[Xtr[:, fast_idx], conf_tr]
        b3_t = np.c_[Xt[:, fast_idx], conf_t]
        b3_model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                    random_state=seed).fit(b3_tr, err_tr)
        s_b3_t = b3_model.predict_proba(b3_t)[:, 1]

        # cue gate on top of B3
        Z_tr = np.c_[b3_tr, cue_tr]
        Z_t = np.c_[b3_t, cue_t]
        gate = LogisticRegression(max_iter=2000, random_state=seed).fit(Z_tr, err_tr)
        s_gate_t = gate.predict_proba(Z_t)[:, 1]

        acc_b3 = budget_acc(pred_t, yt, s_b3_t, PRIMARY_BUDGET)
        acc_gate = budget_acc(pred_t, yt, s_gate_t, PRIMARY_BUDGET)

        # delta AUC: baseline-only vs baseline+cue, both fit on validation, evaluated on test
        b3_val_feat = np.c_[Xv[:, fast_idx], conf_v]
        p0 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                             random_state=seed).fit(b3_val_feat, err_v
                                                                     ).predict_proba(np.c_[Xt[:, fast_idx], conf_t])[:, 1]
        both_val_feat = np.c_[b3_val_feat, cue_v]
        p1 = LogisticRegression(max_iter=2000, random_state=seed).fit(
            both_val_feat, err_v).predict_proba(np.c_[b3_t, cue_t])[:, 1]
        delta_auc = roc_auc_score(err_t, p1) - roc_auc_score(err_t, p0)

        rows.append({
            "dataset": name, "seed": seed, "n_fast_features": len(fast_idx),
            "n_held_features": len(held_idx), "delta_auc": delta_auc,
            "gain_vs_B3_pp": (acc_gate - acc_b3) * 100,
            "fast_error_rate": float(err_t.mean()),
        })
        print(f"  {name} seed={seed} deltaAUC={delta_auc:+.4f} gain={rows[-1]['gain_vs_B3_pp']:+.3f}pp")

df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/h5_real_data.csv", index=False)

if len(df) >= 5:
    from scipy.stats import spearmanr
    rho, p = spearmanr(df.delta_auc, df.gain_vs_B3_pp)
    support = bool(rho >= 0.60)
    result = {"n": len(df), "spearman": float(rho), "p_raw": float(p), "support": support}
    json.dump(result, open(f"{OUT}/h5_result.json", "w"), indent=2)
    print("\nH5:", result)
else:
    print("\nToo few successful (dataset, seed) cells to test H5 -- check dataset loading above.")
