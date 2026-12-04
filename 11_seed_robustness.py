# =============================================================================
# Stage 11 — ROBUSTNESS OF THE DEEP MODELS TO THE RANDOM SEED
# A Colab re-run (different PyTorch / scikit-learn versions) moved FAMGain-Net's
# MAE from 4.66 to 4.77 dB while ridge moved by 0.02 dB. Differences between
# neural models of ~0.1 dB are therefore within run-to-run variation, and a
# single run cannot support them.
#
# Here the neural models are re-trained with 5 base seeds (42, 1, 2, 3, 4) on the
# SAME patient-grouped outer folds. The seed changes weight initialisation,
# dropout masks, the inner 20% validation split used for model selection, and
# the 5 ensemble members. Ridge, gradient boosting and NAL-NL2 are deterministic
# given the folds and are shown once.
#
# Run first:   for s in 1 2 3 4; do SEED=$s python 05_deep_models.py; SEED=$s python 09_famgain_net.py; done
# (seed 42 = the main runs in stage5/ and stage9/)
#
# Reported per model: MAE mean ± SD over seeds, min-max, plausibility rates,
# the paired FAMGain-Net minus MLP difference per seed, and the
# adaptive-conformal coverage of FAMGain-Net per seed.
# =============================================================================
import os, sys, platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GridSearchCV

print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scikit-learn", sklearn.__version__, "|", platform.platform())
OUT = "stage11"; os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 1, 2, 3, 4]
SFX = {s: "" if s == 42 else f"_seed{s}" for s in SEEDS}

d = pd.read_csv("stage3/features.csv"); d = d[d.include_main].reset_index(drop=True)
AUD = [c for c in d.columns if c.startswith("aud_")]
ADJ = [c for c in d.columns if c.startswith("adj_")]
NAL = [c for c in d.columns if c.startswith("nal_")]
FEAT = [c for c in d.columns if c not in ADJ + AUD + ["ID", "fold", "include_main", "clark_grade"]]
Y = d[AUD].to_numpy(float); ids = d.ID.to_numpy(); folds = d.fold.to_numpy()
clark = d.clark_grade.astype(str).to_numpy()

def load(path, label):
    o = pd.read_csv(path)
    assert (o.ID.to_numpy() == ids).all(), path
    return o[[f"{label}|{c}" for c in AUD]].to_numpy()

o4 = pd.read_csv("stage4/oof_predictions.csv")
FIXED = {"NAL-NL2 default": d[NAL].to_numpy(float),
         "Ridge": o4[[f"Ridge residual|{c}" for c in AUD]].to_numpy(),
         "Gradient boosting": o4[[f"GBM residual|{c}" for c in AUD]].to_numpy()}
NEURAL = {"MLP": ("stage5{}/oof_predictions_deep.csv", "MLP residual"),
          "Wide&Deep": ("stage5{}/oof_predictions_deep.csv", "Wide&Deep residual"),
          "FAMGain-Net": ("stage9{}/oof_predictions_famgain.csv", "FAMGain-Net"),
          "FAMGain without monotone assembly": ("stage9{}/oof_predictions_famgain.csv", "FAMGain without monotone assembly"),
          "FAMGain without frequency alignment": ("stage9{}/oof_predictions_famgain.csv", "FAMGain without frequency alignment")}
P = {m: {s: load(tpl.format(SFX[s]), lab) for s in SEEDS} for m, (tpl, lab) in NEURAL.items()}

def mae(G): return np.abs(G - Y).mean()
def plaus(G):
    g = np.rint(G).reshape(-1, 3, 6)
    return (100 * ((g[:, 0] < g[:, 1]) | (g[:, 1] < g[:, 2])).any(1).mean(),
            100 * ((30.0 / (30.0 + g[:, 2] - g[:, 0])) < 1).any(1).mean(),
            100 * (g[:, 0:2] < 0).any((1, 2)).mean())

# ---- per-seed table ---------------------------------------------------------
per = []
for m in P:
    for s in SEEDS:
        lv, ex, ng = plaus(P[m][s])
        per.append({"Model": m, "Seed": s, "MAE, dB": round(mae(P[m][s]), 3),
                    "Level-order violation %": round(lv, 1), "Expansion %": round(ex, 1), "Negative gain %": round(ng, 1)})
per = pd.DataFrame(per)

# ---- summary over seeds --------------------------------------------------------
rows = []
for m, G in FIXED.items():
    lv, ex, ng = plaus(G)
    rows.append({"Model": m, "Seeds": "deterministic", "MAE mean, dB": round(mae(G), 2), "SD": 0.0,
                 "Min-max, dB": f"{mae(G):.2f}", "Level-order %": f"{lv:.1f}", "Expansion %": f"{ex:.1f}",
                 "Negative gain %": f"{ng:.1f}"})
for m in P:
    q = per[per.Model == m]
    rows.append({"Model": m, "Seeds": len(SEEDS), "MAE mean, dB": round(q["MAE, dB"].mean(), 2),
                 "SD": round(q["MAE, dB"].std(ddof=1), 3),
                 "Min-max, dB": f"{q['MAE, dB'].min():.2f}-{q['MAE, dB'].max():.2f}",
                 "Level-order %": f"{q['Level-order violation %'].mean():.1f} ({q['Level-order violation %'].min():.1f}-{q['Level-order violation %'].max():.1f})",
                 "Expansion %": f"{q['Expansion %'].mean():.1f}",
                 "Negative gain %": f"{q['Negative gain %'].mean():.1f}"})
# average of the 5 seed runs (a 25-network ensemble) as a secondary, more stable estimate
for m in ["MLP", "FAMGain-Net"]:
    G = np.mean([P[m][s] for s in SEEDS], 0); lv, ex, ng = plaus(G)
    rows.append({"Model": f"{m}, average of 5 seed runs", "Seeds": "pooled", "MAE mean, dB": round(mae(G), 2), "SD": "",
                 "Min-max, dB": "", "Level-order %": f"{lv:.1f}", "Expansion %": f"{ex:.1f}", "Negative gain %": f"{ng:.1f}"})
summary = pd.DataFrame(rows)

# ---- paired differences per seed ------------------------------------------------
pairs = []
for a, b in [("FAMGain-Net", "MLP"), ("FAMGain-Net", "Ridge"), ("MLP", "Ridge"),
             ("FAMGain-Net", "FAMGain without frequency alignment"), ("FAMGain-Net", "FAMGain without monotone assembly")]:
    diffs = [mae(P[a][s]) - (mae(FIXED[b]) if b in FIXED else mae(P[b][s])) for s in SEEDS]
    pairs.append({"Comparison": f"{a} minus {b}", "Mean difference, dB": round(np.mean(diffs), 3),
                  "SD over seeds": round(np.std(diffs, ddof=1), 3),
                  "Range, dB": f"{min(diffs):+.3f} to {max(diffs):+.3f}",
                  "Seeds where first is better": f"{sum(x < 0 for x in diffs)} of {len(SEEDS)}"})
pairs = pd.DataFrame(pairs)

# ---- Clark-grade MAE mean over seeds ------------------------------------------------
GR = ["Mild", "Moderate", "Moderately severe", "Severe", "Profound"]
cg = pd.DataFrame({m: [np.mean([np.abs(P[m][s][clark == g] - Y[clark == g]).mean() for s in SEEDS]) for g in GR]
                   for m in ["MLP", "FAMGain-Net"]}, index=GR).round(2)
cg.insert(0, "Ridge", [np.abs(FIXED["Ridge"][clark == g] - Y[clark == g]).mean().round(2) for g in GR])
cg.insert(0, "NAL-NL2", [np.abs(FIXED["NAL-NL2 default"][clark == g] - Y[clark == g]).mean().round(2) for g in GR])
cg.insert(0, "Ears", [(clark == g).sum() for g in GR]); cg.index.name = "Clark grade (MAE, dB; neural = mean of 5 seeds)"

# ---- adaptive conformal coverage of FAMGain-Net per seed (same method as stage 10) ----
X = d[FEAT]
def ridge_cv():
    return GridSearchCV(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge()),
                        {"ridge__alpha": np.logspace(-2, 3, 11)}, cv=GroupKFold(4), scoring="neg_mean_absolute_error")
cov = []
for s in SEEDS:
    F = P["FAMGain-Net"][s]; R = Y - F; ea = np.abs(R).mean(1)
    lo, hi = np.zeros_like(Y), np.zeros_like(Y)
    for k in range(5):
        cal, te = folds != k, folds == k
        dm = ridge_cv().fit(X[cal], np.log(ea[cal] + 0.5), groups=ids[cal])
        sc, st = np.exp(dm.predict(X[cal])), np.exp(dm.predict(X[te]))
        S = np.abs(R[cal]) / sc[:, None]; n = cal.sum()
        q = np.quantile(S, min(1.0, np.ceil((n + 1) * 0.9) / n), axis=0, method="higher")
        lo[te], hi[te] = F[te] - q * st[:, None], F[te] + q * st[:, None]
    c = (Y >= lo) & (Y <= hi)
    cov.append({"Seed": s, "Coverage, all": round(100 * c.mean(), 1), "Mean half-width, dB": round(((hi - lo) / 2).mean(), 2),
                **{f"Coverage {g}": round(100 * c[clark == g].mean(), 1) for g in GR}})
cov = pd.DataFrame(cov)

with pd.ExcelWriter(f"{OUT}/stage11_seed_robustness.xlsx") as xw:
    summary.to_excel(xw, sheet_name="Summary over seeds", index=False)
    pairs.to_excel(xw, sheet_name="Paired differences", index=False)
    per.to_excel(xw, sheet_name="Per seed", index=False)
    cg.to_excel(xw, sheet_name="By Clark grade")
    cov.to_excel(xw, sheet_name="Conformal coverage per seed", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(summary.to_string(index=False)); print(pairs.to_string(index=False)); print(cg.to_string()); print(cov.to_string(index=False))
print(f"Saved {OUT}/stage11_seed_robustness.xlsx")
