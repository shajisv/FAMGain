# =============================================================================
# Stage 10 — (A) TWO-STAGE (HURDLE) MODEL and (B) PREDICTION UNCERTAINTY
# Same main cohort (706 ears, 465 patients) and the same 5 patient-grouped folds.
#
# (A) Two-stage model
#   Stage 1: classify "near-default" ears, where the audiologist kept the
#            NAL-NL2 default nearly unchanged: mean |adjustment| over the 18
#            targets <= 3 dB (135 ears, 19%). Logistic regression (L2, inner CV)
#            and gradient boosting; AUC with patient-cluster bootstrap CI.
#   Stage 2: ridge trained only on the adjusted ears of the training fold;
#            the near-default regime predicts NAL-NL2 + the mean adjustment of
#            near-default training ears.
#   Combination: soft  G = p * G_default + (1 - p) * G_adjusted
#                hard  G = G_default if p > 0.5 else G_adjusted
#                FAMGain blend: G = p * G_default + (1 - p) * FAMGain-Net
#   (A convex blend of two gain sets that both satisfy G50 >= G65 >= G80 also
#    satisfies it, so the FAMGain blend keeps the level order where NAL-NL2 does.)
#
# (B) Uncertainty for FAMGain-Net predictions: cross-fold, locally adaptive
#     split-conformal intervals.
#   For test fold k, only the other folds' out-of-fold residuals are used:
#     1. difficulty model: ridge predicting log(mean |residual| + 0.5) from the
#        46 features -> sigma_i (dB scale) for every ear
#     2. conformity score per target j: s_ij = |residual_ij| / sigma_i
#     3. q_j = finite-sample (1 - alpha) quantile of s_.j
#     4. interval for a test ear: prediction_ij +/- q_j * sigma_i
#   Compared with constant-width intervals (sigma = 1). Coverage is marginal
#   over ears; exchangeability holds at the patient level only approximately.
#   Triage: flag the ears with the largest sigma for careful manual fitting and
#   report the error in the ears that are not flagged.
# =============================================================================
import os, sys, platform, random
import numpy as np
import pandas as pd
import sklearn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegressionCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import roc_auc_score

SEED = 42
random.seed(SEED); np.random.seed(SEED); rng = np.random.default_rng(SEED)
print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scikit-learn", sklearn.__version__, "|", platform.platform())
OUT = "stage10"; os.makedirs(OUT, exist_ok=True)

d = pd.read_csv("stage3/features.csv"); d = d[d.include_main].reset_index(drop=True)
ADJ = [c for c in d.columns if c.startswith("adj_")]
AUD = [c for c in d.columns if c.startswith("aud_")]
NAL = [c for c in d.columns if c.startswith("nal_")]
FEAT = [c for c in d.columns if c not in ADJ + AUD + ["ID", "fold", "include_main", "clark_grade"]]
assert len(FEAT) == 46
groups, folds = d.ID.to_numpy(), d.fold.to_numpy()
X = d[FEAT]; Y = d[AUD].to_numpy(float); A = d[ADJ].to_numpy(float); N = d[NAL].to_numpy(float)
clark = d.clark_grade.astype(str).to_numpy()
GRADES = ["Mild", "Moderate", "Moderately severe", "Severe", "Profound"]

o4 = pd.read_csv("stage4/oof_predictions.csv"); o9 = pd.read_csv("stage9/oof_predictions_famgain.csv")
assert (o4.ID.to_numpy() == groups).all() and (o9.ID.to_numpy() == groups).all()
RIDGE = o4[[f"Ridge residual|{c}" for c in AUD]].to_numpy()
FAMGain = o9[[f"FAMGain-Net|{c}" for c in AUD]].to_numpy()

def boot(v, ids=groups, B=2000):
    s = pd.DataFrame({"v": v, "id": ids}).groupby("id")["v"].agg(["sum", "count"])
    su, cn = s["sum"].to_numpy(), s["count"].to_numpy(); n = len(s)
    idx = rng.integers(0, n, size=(B, n)); return np.percentile(su[idx].sum(1) / cn[idx].sum(1), [2.5, 97.5])

def boot_auc(y, p, B=1000):
    ids = np.unique(groups); pos = {g: np.where(groups == g)[0] for g in ids}; out = []
    for _ in range(B):
        idx = np.concatenate([pos[g] for g in rng.choice(ids, len(ids))])
        if 0 < y[idx].sum() < len(idx): out.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(out, [2.5, 97.5])

def ridge_cv():
    return GridSearchCV(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge()),
                        {"ridge__alpha": np.logspace(-2, 3, 11)}, cv=GroupKFold(4),
                        scoring="neg_mean_absolute_error")

# =============================================================================
# (A) Two-stage model
# =============================================================================
THR = 3.0
near = (np.abs(A).mean(1) <= THR).astype(int)
print(f"\n(A) near-default ears (mean |adj| <= {THR} dB): {near.sum()} of {len(d)}")
p_lr, p_gb = np.zeros(len(d)), np.zeros(len(d))
G_def, G_adj = np.zeros_like(Y), np.zeros_like(Y)
for k in range(5):
    tr, te = folds != k, folds == k
    inner = list(GroupKFold(4).split(X[tr], near[tr], groups[tr]))      # grouped inner CV for C
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegressionCV(Cs=10, cv=inner, scoring="roc_auc", max_iter=5000))
    lr.fit(X[tr], near[tr])
    p_lr[te] = lr.predict_proba(X[te])[:, 1]
    gb = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=8,
                                        min_samples_leaf=20, l2_regularization=1.0, random_state=SEED)
    p_gb[te] = gb.fit(X[tr], near[tr]).predict_proba(X[te])[:, 1]
    G_def[te] = N[te] + A[tr & (near == 1)].mean(0)
    adj_tr = tr & (near == 0)
    G_adj[te] = N[te] + ridge_cv().fit(X[adj_tr], A[adj_tr], groups=groups[adj_tr]).predict(X[te])

auc_rows = []
for name, p in [("Logistic regression", p_lr), ("Gradient boosting", p_gb)]:
    lo, hi = boot_auc(near, p)
    auc_rows.append({"Stage-1 classifier": name, "AUC": round(roc_auc_score(near, p), 3), "95% CI": f"{lo:.2f}-{hi:.2f}"})
t_auc = pd.DataFrame(auc_rows); print(t_auc.to_string(index=False))
p = p_lr if roc_auc_score(near, p_lr) >= roc_auc_score(near, p_gb) else p_gb

M = {"NAL-NL2 default": N, "Ridge (one stage)": RIDGE, "FAMGain-Net": FAMGain,
     "Two-stage ridge, soft": p[:, None] * G_def + (1 - p[:, None]) * G_adj,
     "Two-stage ridge, hard": np.where(p[:, None] > 0.5, G_def, G_adj),
     "FAMGain-Net + stage-1 blend": p[:, None] * G_def + (1 - p[:, None]) * FAMGain}
ear = {m: np.abs(P - Y).mean(1) for m, P in M.items()}
rows = []
for m, P in M.items():
    lo, hi = boot(ear[m]); r = {"Model": m, "MAE, dB": round(ear[m].mean(), 2), "95% CI": f"{lo:.2f}-{hi:.2f}",
                                "MAE near-default ears": round(ear[m][near == 1].mean(), 2),
                                "MAE adjusted ears": round(ear[m][near == 0].mean(), 2)}
    for ref in ["Ridge (one stage)", "FAMGain-Net"]:
        dd = ear[m] - ear[ref]; a, b = boot(dd); r[f"vs {ref}, dB (95% CI)"] = f"{dd.mean():+.2f} ({a:+.2f} to {b:+.2f})"
    g = np.rint(P).reshape(-1, 3, 6)
    r["Level-order violation, % ears"] = round(100 * ((g[:, 0] < g[:, 1]) | (g[:, 1] < g[:, 2])).any(1).mean(), 1)
    rows.append(r)
t_two = pd.DataFrame(rows)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
print(t_two.to_string(index=False))
t_auc_grade = pd.DataFrame({"Ears": [(clark == g).sum() for g in GRADES],
                            "Near-default ears": [int(near[clark == g].sum()) for g in GRADES],
                            "Mean stage-1 probability": [round(p[clark == g].mean(), 2) for g in GRADES]}, index=GRADES)

# =============================================================================
# (B) Adaptive conformal intervals for FAMGain-Net
# =============================================================================
Rsd = Y - FAMGain                                   # out-of-fold residuals, dB
ear_abs = np.abs(Rsd).mean(1)
res = {}
for alpha in (0.10, 0.20):
    for kind in ("adaptive", "constant"):
        lo_b, hi_b, sig = np.zeros_like(Y), np.zeros_like(Y), np.ones(len(d))
        for k in range(5):
            cal, te = folds != k, folds == k     # other folds' residuals are all out-of-fold
            if kind == "adaptive":
                dm = ridge_cv().fit(X[cal], np.log(ear_abs[cal] + 0.5), groups=groups[cal])
                s_cal = np.exp(dm.predict(X[cal])); s_te = np.exp(dm.predict(X[te]))
            else:
                s_cal, s_te = np.ones(cal.sum()), np.ones(te.sum())
            S = np.abs(Rsd[cal]) / s_cal[:, None]; n = cal.sum()
            q = np.quantile(S, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), axis=0, method="higher")
            lo_b[te] = FAMGain[te] - q * s_te[:, None]; hi_b[te] = FAMGain[te] + q * s_te[:, None]; sig[te] = s_te
        cov = (Y >= lo_b) & (Y <= hi_b)
        res[(alpha, kind)] = dict(cov=cov, half=(hi_b - lo_b) / 2, sigma=sig)

rows = []
for (alpha, kind), r in res.items():
    cv_t = r["cov"].mean(0)
    row = {"Nominal coverage": f"{int(100*(1-alpha))}%", "Interval": kind,
           "Coverage, all targets": f"{100*r['cov'].mean():.1f}%",
           "Coverage range over 18 targets": f"{100*cv_t.min():.1f}-{100*cv_t.max():.1f}%",
           "Mean half-width, dB": round(r["half"].mean(), 2),
           "Half-width P10-P90, dB": f"{np.percentile(r['half'].mean(1), 10):.1f}-{np.percentile(r['half'].mean(1), 90):.1f}"}
    for g in GRADES:
        m = clark == g; row[f"Coverage {g}"] = f"{100*r['cov'][m].mean():.0f}%"
    rows.append(row)
t_cov = pd.DataFrame(rows); print(t_cov.to_string(index=False))

sig = res[(0.10, "adaptive")]["sigma"]
rho, pval = spearmanr(sig, ear_abs)
print(f"Spearman(predicted difficulty, actual ear MAE) = {rho:.2f} (p = {pval:.1e})")
tri = []
order = np.argsort(-sig)
for frac in (0.0, 0.10, 0.20, 0.30):
    nflag = int(round(frac * len(d))); flag = np.zeros(len(d), bool); flag[order[:nflag]] = True
    keep = ~flag
    tri.append({"Ears flagged for careful fitting": f"{int(100*frac)}% ({nflag})",
                "FAMGain MAE, unflagged ears, dB": round(ear_abs[keep].mean(), 2),
                "FAMGain MAE, flagged ears, dB": round(ear_abs[flag].mean(), 2) if nflag else "",
                "Unflagged ears with MAE > 10 dB": f"{100*(ear_abs[keep] > 10).mean():.1f}%",
                "Flagged ears that are Severe/Profound": f"{100*np.isin(clark[flag], ['Severe','Profound']).mean():.0f}%" if nflag else ""})
t_tri = pd.DataFrame(tri); print(t_tri.to_string(index=False))

with pd.ExcelWriter(f"{OUT}/stage10_two_stage_uncertainty.xlsx") as xw:
    t_auc.to_excel(xw, sheet_name="A Stage-1 AUC", index=False)
    t_auc_grade.to_excel(xw, sheet_name="A Near-default by grade")
    t_two.to_excel(xw, sheet_name="A Two-stage results", index=False)
    t_cov.to_excel(xw, sheet_name="B Interval coverage", index=False)
    pd.DataFrame({"Spearman rho (difficulty vs actual ear MAE)": [round(rho, 2)], "p": [pval]}).to_excel(
        xw, sheet_name="B Difficulty validity", index=False)
    t_tri.to_excel(xw, sheet_name="B Triage", index=False)
oi = d[["ID", "fold"]].copy(); oi["near_default_prob"] = p; oi["difficulty_sigma_dB"] = sig
r90 = res[(0.10, "adaptive")]
for j, c in enumerate(AUD):
    oi[f"pred|{c}"] = FAMGain[:, j]; oi[f"half90|{c}"] = r90["half"][:, j]
oi.to_csv(f"{OUT}/famgain_intervals_90.csv", index=False)

# Figure — risk-coverage: error in retained ears as more uncertain ears are flagged
INK, MUTED, GRID, AXIS = "#0b0b0b", "#5c5c5c", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False})
fr = np.linspace(0, 0.5, 51)
def curve(rank):
    return [ear_abs[np.sort(rank[int(round(f * len(d))):])].mean() for f in fr]
rand = np.mean([curve(rng.permutation(len(d))) for _ in range(200)], 0)
fig, ax = plt.subplots(figsize=(6.0, 3.8))
ax.plot(100 * fr, curve(order), color="#257de0", lw=2, label="Flag by predicted difficulty")
ax.plot(100 * fr, curve(np.argsort(-ear_abs)), color="#5c5c5c", lw=1.2, ls=":", label="Oracle (true error, unattainable)")
ax.plot(100 * fr, rand, color="#f47230", lw=2, label="Flag at random")
ax.set_xlabel("Ears flagged for careful manual fitting (%)"); ax.set_ylabel("FAMGain-Net MAE in unflagged ears (dB)")
ax.legend(fontsize=8, loc="lower left")
ax.set_title("Predicted difficulty identifies ears where the model is less reliable", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/fig12_triage_risk_coverage.png", dpi=300); plt.close(fig)
print(f"Saved {OUT}/stage10_two_stage_uncertainty.xlsx, famgain_intervals_90.csv, fig12")
