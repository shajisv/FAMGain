# =============================================================================
# Stage 4 — BASELINES (main cohort, 5 fixed patient-grouped folds from Stage 3)
#
# Models (all evaluated out-of-fold on the SAME folds):
#   B0  NAL-NL2 default           predict adjustment = 0 (the software itself)
#   B1  Mean adjustment           predict training-fold mean adjustment per target
#   R   Ridge, residual           predict 18 adjustments, add back NAL-NL2
#   G   Gradient boosting, resid. HistGradientBoosting per target
#   Rd  Ridge, direct             predict 18 audiologist gains directly
#   Gd  Gradient boosting, direct
#
# Features : 46 from Stage 3 (incl. prior_ha_use) (no audiologist-derived column; checked below)
# Targets  : residual adj_* (dB) or direct aud_* (dB); all errors reported on
#            the audiologist-set gain scale, so every model is comparable.
# Leakage  : imputation/scaling fitted inside each training fold only;
#            ridge alpha tuned by an inner GroupKFold on training patients only.
# Uncertainty: 95% CIs from a patient-cluster bootstrap of out-of-fold errors.
# =============================================================================
import os, sys, platform, random, time
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GridSearchCV

SEED = 42
random.seed(SEED); np.random.seed(SEED)
rng = np.random.default_rng(SEED)
print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scikit-learn", sklearn.__version__, "|", platform.platform())

OUT = "stage4"; os.makedirs(OUT, exist_ok=True)
d = pd.read_csv("stage3/features.csv")
d = d[d.include_main].reset_index(drop=True)

ADJ = [c for c in d.columns if c.startswith("adj_")]
AUD = [c for c in d.columns if c.startswith("aud_")]
NAL = [c for c in d.columns if c.startswith("nal_")]
FEAT = [c for c in d.columns if c not in ADJ + AUD + ["ID", "fold", "include_main", "clark_grade"]]
assert len(FEAT) == 46 and len(ADJ) == len(AUD) == len(NAL) == 18
assert not [c for c in FEAT if c.startswith(("adj_", "aud_"))]
print(f"Features ({len(FEAT)}): {', '.join(FEAT)}")
print(f"Targets: 18 x (residual adj_*, direct aud_*)  |  ears {len(d)}, patients {d.ID.nunique()}")

X, groups, folds = d[FEAT], d.ID.to_numpy(), d.fold.to_numpy()
Y_adj, Y_aud, NALv = d[ADJ].to_numpy(float), d[AUD].to_numpy(float), d[NAL].to_numpy(float)

def ridge_model():
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
    return GridSearchCV(pipe, {"ridge__alpha": np.logspace(-2, 3, 11)},
                        cv=GroupKFold(n_splits=4), scoring="neg_mean_absolute_error")

def hgb_fit_predict(Xtr, ytr, Xte):
    out = np.zeros((len(Xte), ytr.shape[1]))
    for j in range(ytr.shape[1]):
        m = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05, max_iter=300,
                                          max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
                                          random_state=SEED)
        out[:, j] = m.fit(Xtr, ytr[:, j]).predict(Xte)
    return out

# ----------------------------------------------------------------------------
# Out-of-fold predictions on the audiologist-gain scale
# ----------------------------------------------------------------------------
pred = {k: np.zeros_like(Y_aud) for k in ["B0 NAL-NL2 default", "B1 Mean adjustment",
                                          "Ridge residual", "GBM residual", "Ridge direct", "GBM direct"]}
alphas = []
t0 = time.time()
for k in range(5):
    tr, te = folds != k, folds == k
    pred["B0 NAL-NL2 default"][te] = NALv[te]
    pred["B1 Mean adjustment"][te] = NALv[te] + Y_adj[tr].mean(0)

    r = ridge_model().fit(X[tr], Y_adj[tr], groups=groups[tr])
    pred["Ridge residual"][te] = NALv[te] + r.predict(X[te]); alphas.append(r.best_params_["ridge__alpha"])
    r = ridge_model().fit(X[tr], Y_aud[tr], groups=groups[tr])
    pred["Ridge direct"][te] = r.predict(X[te])

    pred["GBM residual"][te] = NALv[te] + hgb_fit_predict(X[tr], Y_adj[tr], X[te])
    pred["GBM direct"][te] = hgb_fit_predict(X[tr], Y_aud[tr], X[te])
    print(f"  fold {k} done ({time.time()-t0:.0f}s)")
print("Ridge residual alpha per fold:", alphas)

# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def boot_ci(ear_values, B=2000):
    """Patient-cluster bootstrap 95% CI of the mean of a per-ear quantity."""
    s = pd.DataFrame({"v": ear_values, "id": groups}).groupby("id")["v"].agg(["sum", "count"])
    su, cn = s["sum"].to_numpy(), s["count"].to_numpy(); n = len(s)
    idx = rng.integers(0, n, size=(B, n))
    return np.percentile(su[idx].sum(1) / cn[idx].sum(1), [2.5, 97.5])

base_err = np.abs(pred["B0 NAL-NL2 default"] - Y_aud).mean(1)
mean_err = np.abs(pred["B1 Mean adjustment"] - Y_aud).mean(1)
rows, per_target = [], {}
for name, P in pred.items():
    E = P - Y_aud
    ear_mae = np.abs(E).mean(1)
    lo, hi = boot_ci(ear_mae)
    dlo, dhi = boot_ci(ear_mae - base_err)
    mlo, mhi = boot_ci(ear_mae - mean_err)
    rows.append({"Model": name,
                 "MAE, dB": round(np.abs(E).mean(), 2), "MAE 95% CI": f"{lo:.2f}-{hi:.2f}",
                 "RMSE, dB": round(np.sqrt((E**2).mean()), 2),
                 "Within +/-3 dB": f"{100*(np.abs(E) <= 3).mean():.1f}%",
                 "Within +/-5 dB": f"{100*(np.abs(E) <= 5).mean():.1f}%",
                 "MAE change vs NAL-NL2, dB (95% CI)": f"{(ear_mae-base_err).mean():+.2f} ({dlo:+.2f} to {dhi:+.2f})",
                 "MAE change vs mean-adjustment, dB (95% CI)": f"{(ear_mae-mean_err).mean():+.2f} ({mlo:+.2f} to {mhi:+.2f})",
                 "Ears improved vs NAL-NL2": f"{100*(ear_mae < base_err).mean():.1f}%"})
    per_target[name] = np.abs(E).mean(0).round(2)
summary = pd.DataFrame(rows)
pt = pd.DataFrame(per_target, index=[c.replace("aud_", "") for c in AUD])
pt.index.name = "Target (level_band)"
fold_mae = pd.DataFrame({n: [np.abs(P[folds == k] - Y_aud[folds == k]).mean().round(2) for k in range(5)]
                         for n, P in pred.items()}, index=[f"fold {k}" for k in range(5)])

with pd.ExcelWriter(f"{OUT}/stage4_baselines.xlsx") as xw:
    summary.to_excel(xw, sheet_name="Summary", index=False)
    pt.to_excel(xw, sheet_name="MAE per target")
    fold_mae.to_excel(xw, sheet_name="MAE per fold")
oof = d[["ID", "fold"]].copy()
for n, P in pred.items():
    for j, c in enumerate(AUD): oof[f"{n}|{c}"] = P[:, j]
oof.to_csv(f"{OUT}/oof_predictions.csv", index=False)

pd.set_option("display.width", 250)
print(summary.to_string(index=False)); print(pt.to_string()); print(fold_mae.to_string())
