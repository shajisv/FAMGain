# =============================================================================
# Stage 6 — EVALUATION
# Uses the out-of-fold (OOF) predictions of Stages 4 and 5 (same ears, same folds).
#   6a  Performance by subgroup (Clark grade, loss type, device, prior HA use,
#       sex, age group, bilateral fitting) with patient-cluster bootstrap 95% CIs
#   6b  Ears where the model is worse than NAL-NL2: who are they?
#   6c  Calibration: predicted vs observed adjustment (slope, intercept) per target
#   6d  Ear-level error distribution (clinically readable)
#   6e  Sensitivity: (i) model trained on the main cohort applied to the 55 ears
#       excluded for audiogram age > 365 d; (ii) full 5-fold CV re-run on all
#       761 ears (Ridge, new patient-grouped folds)
# Models evaluated: NAL-NL2 default, mean adjustment, Ridge residual, MLP residual.
# Units: dB throughout. Errors are on the audiologist-set gain scale.
# =============================================================================
import os, sys, platform, random
import numpy as np
import pandas as pd
import sklearn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import GroupKFold, GridSearchCV, StratifiedGroupKFold

SEED = 42
random.seed(SEED); np.random.seed(SEED); rng = np.random.default_rng(SEED)
print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scikit-learn", sklearn.__version__, "|", platform.platform())
OUT = "stage6"; os.makedirs(OUT, exist_ok=True)

full = pd.read_csv("stage3/features.csv")
aud_meta = pd.read_csv("audit_clean_dedup.csv")[["ID", "Ear Type", "loss_type_clinical", "device_family", "Previous Fitting", "Sex"]]
assert len(aud_meta) == len(full)
full = pd.concat([full, aud_meta.drop(columns="ID")], axis=1)
d = full[full.include_main].reset_index(drop=True)

ADJ = [c for c in d.columns if c.startswith("adj_")]
AUD = [c for c in d.columns if c.startswith("aud_")]
NAL = [c for c in d.columns if c.startswith("nal_")]
FEAT = [c for c in pd.read_csv("stage3/features.csv", nrows=1).columns
        if c not in ADJ + AUD + ["ID", "fold", "include_main", "clark_grade"]]
assert len(FEAT) == 46
Yaud, Yadj, NALv = d[AUD].to_numpy(float), d[ADJ].to_numpy(float), d[NAL].to_numpy(float)
groups = d.ID.to_numpy()

o4, o5 = pd.read_csv("stage4/oof_predictions.csv"), pd.read_csv("stage5/oof_predictions_deep.csv")
assert (o4.ID.to_numpy() == groups).all() and (o5.ID.to_numpy() == groups).all()
P = {"NAL-NL2 default": o4[[f"B0 NAL-NL2 default|{c}" for c in AUD]].to_numpy(),
     "Mean adjustment": o4[[f"B1 Mean adjustment|{c}" for c in AUD]].to_numpy(),
     "Ridge": o4[[f"Ridge residual|{c}" for c in AUD]].to_numpy(),
     "MLP": o5[[f"MLP residual|{c}" for c in AUD]].to_numpy()}
EAR = {m: np.abs(p - Yaud).mean(1) for m, p in P.items()}

def boot(values, ids, B=2000):
    s = pd.DataFrame({"v": values, "id": ids}).groupby("id")["v"].agg(["sum", "count"])
    su, cn = s["sum"].to_numpy(), s["count"].to_numpy(); n = len(s)
    idx = rng.integers(0, n, size=(B, n))
    return np.percentile(su[idx].sum(1) / cn[idx].sum(1), [2.5, 97.5])

# ----------------------------------------------------------------------------
# 6a Subgroups
# ----------------------------------------------------------------------------
d["age_group"] = pd.cut(d.age, [17, 44, 59, 74, 200], labels=["18-44", "45-59", "60-74", "75+"]).astype(str)
d["prior_use"] = d["Previous Fitting"].fillna("not recorded")
d["fit"] = np.where(d.bilateral_fit == 1, "Bilateral", "Unilateral")
SUB = [("Clark grade", "clark_grade", ["Mild", "Moderate", "Moderately severe", "Severe", "Profound"]),
       ("Loss type", "loss_type_clinical", ["Sensorineural", "Mixed", "Conductive", "BC not available"]),
       ("Device", "device_family", ["RIC", "BTE power (UP)", "Other (CIC/ITE/other)"]),
       ("Prior hearing-aid use", "prior_use", ["No", "Yes"]),
       ("Sex", "Sex", ["Male", "Female"]),
       ("Age group (years)", "age_group", ["18-44", "45-59", "60-74", "75+"]),
       ("Fitting", "fit", ["Unilateral", "Bilateral"])]
rows = []
for f, col, levels in [("All", None, ["Main cohort"])] + SUB:
    for lev in levels:
        m = np.ones(len(d), bool) if col is None else (d[col].astype(str) == lev).to_numpy()
        r = {"Factor": f, "Level": lev, "Ears": int(m.sum()), "Patients": d.ID[m].nunique()}
        for k in P: r[f"MAE {k}, dB"] = round(EAR[k][m].mean(), 2)
        for k in ["Ridge", "MLP"]:
            diff = EAR[k][m] - EAR["NAL-NL2 default"][m]; lo, hi = boot(diff, groups[m])
            r[f"{k} vs NAL-NL2, dB (95% CI)"] = f"{diff.mean():+.2f} ({lo:+.2f} to {hi:+.2f})"
            r[f"{k} vs NAL-NL2 lo"], r[f"{k} vs NAL-NL2 hi"], r[f"{k} vs NAL-NL2 mean"] = lo, hi, diff.mean()
        diff = EAR["MLP"][m] - EAR["Ridge"][m]; lo, hi = boot(diff, groups[m])
        r["MLP vs Ridge, dB (95% CI)"] = f"{diff.mean():+.2f} ({lo:+.2f} to {hi:+.2f})"
        r["Note"] = "n < 30: interpret with caution" if m.sum() < 30 else ""
        rows.append(r)
t_sub = pd.DataFrame(rows)

# ----------------------------------------------------------------------------
# 6b Ears where Ridge is worse than NAL-NL2
# ----------------------------------------------------------------------------
worse = EAR["Ridge"] > EAR["NAL-NL2 default"]
true_mean_adj = Yadj.mean(1)
d["true_mean_adj"] = true_mean_adj
d["worse_than_NAL"] = worse
cmp_cols = {"true_mean_adj": "Observed mean adjustment, dB", "pta_3f": "PTA 0.5/1/2 kHz, dB HL",
            "age": "Age, years", "dev_bte_power": "BTE power device (share)",
            "prior_ha_use": "Prior HA use (share)", "conductive_component": "Conductive component (share)"}
t_worse = pd.DataFrame({
    f"Ridge worse than NAL-NL2 (n = {worse.sum()})": d.loc[worse, list(cmp_cols)].mean().round(2).to_numpy(),
    f"Ridge better (n = {(~worse).sum()})": d.loc[~worse, list(cmp_cols)].mean().round(2).to_numpy()},
    index=list(cmp_cols.values()))
bins = [-100, -2, 2, 5, 10, 15, 100]
BIN_LABELS = ["< -2", "-2 to 2", "2 to 5", "5 to 10", "10 to 15", "> 15"]
d["adj_bin"] = pd.cut(true_mean_adj, bins, labels=BIN_LABELS)
t_bin = d.groupby("adj_bin", observed=False).agg(ears=("ID", "size"),
                                                  share_worse_than_NAL=("worse_than_NAL", "mean")).round(3)
for k in P: t_bin[f"MAE {k}, dB"] = pd.Series(EAR[k]).groupby(d.adj_bin.to_numpy(), observed=False).mean().round(2).to_numpy()
t_bin.index.name = "Observed mean adjustment (dB)"

# ----------------------------------------------------------------------------
# 6c Calibration (residual scale): regress observed adjustment on predicted
# ----------------------------------------------------------------------------
cal = []
for k in ["Ridge", "MLP"]:
    pred_adj = P[k] - NALv
    for j, c in enumerate(ADJ):
        lr = LinearRegression().fit(pred_adj[:, [j]], Yadj[:, j])
        cal.append({"Model": k, "Target": c.replace("adj_", ""), "Calibration slope": round(lr.coef_[0], 2),
                    "Intercept, dB": round(lr.intercept_, 2),
                    "Predicted SD, dB": round(pred_adj[:, j].std(), 2), "Observed SD, dB": round(Yadj[:, j].std(), 2)})
    lr = LinearRegression().fit(pred_adj.mean(1, keepdims=True), true_mean_adj)
    cal.append({"Model": k, "Target": "mean of 18", "Calibration slope": round(lr.coef_[0], 2),
                "Intercept, dB": round(lr.intercept_, 2), "Predicted SD, dB": round(pred_adj.mean(1).std(), 2),
                "Observed SD, dB": round(true_mean_adj.std(), 2)})
t_cal = pd.DataFrame(cal)

# ----------------------------------------------------------------------------
# 6d Ear-level error distribution
# ----------------------------------------------------------------------------
t_ear = pd.DataFrame({k: {"Median ear MAE, dB": round(np.median(v), 2),
                          "Ears with MAE <= 3 dB": f"{100*(v <= 3).mean():.1f}%",
                          "Ears with MAE <= 5 dB": f"{100*(v <= 5).mean():.1f}%",
                          "Ears with MAE > 10 dB": f"{100*(v > 10).mean():.1f}%",
                          "Worst ear MAE, dB": round(v.max(), 1)} for k, v in EAR.items()})

# ----------------------------------------------------------------------------
# 6e Sensitivity analyses (Ridge residual)
# ----------------------------------------------------------------------------
def ridge():
    return GridSearchCV(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge()),
                        {"ridge__alpha": np.logspace(-2, 3, 11)}, cv=GroupKFold(n_splits=5),
                        scoring="neg_mean_absolute_error")

exc = full[~full.include_main].reset_index(drop=True)
r = ridge().fit(d[FEAT], Yadj, groups=groups)
pe = exc[NAL].to_numpy() + r.predict(exc[FEAT])
ye = exc[AUD].to_numpy()
mean_adj_main = Yadj.mean(0)
sens = []
for name, pr in [("NAL-NL2 default", exc[NAL].to_numpy()), ("Mean adjustment (main)", exc[NAL].to_numpy() + mean_adj_main),
                 ("Ridge trained on main cohort", pe)]:
    e = np.abs(pr - ye).mean(1); lo, hi = boot(e, exc.ID.to_numpy())
    sens.append({"Analysis": f"(i) Excluded ears, n = {len(exc)} ({exc.ID.nunique()} patients)", "Model": name,
                 "MAE, dB": round(e.mean(), 2), "95% CI": f"{lo:.2f}-{hi:.2f}"})

allv = full.copy().reset_index(drop=True)
fold_all = np.full(len(allv), -1)
for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                            .split(allv, allv.clark_grade.astype(str), allv.ID)):
    fold_all[te] = k
Ya, Na = allv[AUD].to_numpy(float), allv[NAL].to_numpy(float)
Aa = Ya - Na
pr_r, pr_m = np.zeros_like(Ya), np.zeros_like(Ya)
for k in range(5):
    tr, te = fold_all != k, fold_all == k
    pr_r[te] = Na[te] + ridge().fit(allv.loc[tr, FEAT], Aa[tr], groups=allv.ID[tr]).predict(allv.loc[te, FEAT])
    pr_m[te] = Na[te] + Aa[tr].mean(0)
for name, pr in [("NAL-NL2 default", Na), ("Mean adjustment", pr_m), ("Ridge", pr_r)]:
    e = np.abs(pr - Ya).mean(1); lo, hi = boot(e, allv.ID.to_numpy())
    sens.append({"Analysis": f"(ii) 5-fold CV on all ears, n = {len(allv)} ({allv.ID.nunique()} patients)",
                 "Model": name, "MAE, dB": round(e.mean(), 2), "95% CI": f"{lo:.2f}-{hi:.2f}"})
for name in ["NAL-NL2 default", "Mean adjustment", "Ridge"]:
    e = EAR[name]; lo, hi = boot(e, groups)
    sens.append({"Analysis": f"Reference: main cohort CV, n = {len(d)}", "Model": name,
                 "MAE, dB": round(e.mean(), 2), "95% CI": f"{lo:.2f}-{hi:.2f}"})
t_sens = pd.DataFrame(sens)

with pd.ExcelWriter(f"{OUT}/stage6_evaluation.xlsx") as xw:
    t_sub.drop(columns=[c for c in t_sub if c.endswith((" lo", " hi", " mean"))]).to_excel(xw, sheet_name="6a Subgroups", index=False)
    t_worse.to_excel(xw, sheet_name="6b Worse than NAL - profile")
    t_bin.to_excel(xw, sheet_name="6b By observed adjustment")
    t_cal.to_excel(xw, sheet_name="6c Calibration", index=False)
    t_ear.to_excel(xw, sheet_name="6d Ear-level errors")
    t_sens.to_excel(xw, sheet_name="6e Sensitivity", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(t_sub[["Factor", "Level", "Ears", "MAE NAL-NL2 default, dB", "MAE Mean adjustment, dB", "MAE Ridge, dB",
             "MAE MLP, dB", "Ridge vs NAL-NL2, dB (95% CI)", "MLP vs Ridge, dB (95% CI)"]].to_string(index=False))
print(t_worse.to_string()); print(t_bin.to_string()); print(t_cal[t_cal.Target == "mean of 18"].to_string(index=False))
print("Ridge per-target slopes:", t_cal[(t_cal.Model == "Ridge") & (t_cal.Target != "mean of 18")]["Calibration slope"].describe().round(2).to_dict())
print(t_ear.to_string()); print(t_sens.to_string(index=False))

# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
INK, MUTED, GRID, AXIS = "#0b0b0b", "#5c5c5c", "#e7e7e7", "#c2c2c2"
C = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False})

# Fig 6 — improvement over NAL-NL2 by subgroup (Ridge and MLP)
ts = t_sub[t_sub.Factor != "All"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6.6, 8.2))
ypos, labels, y = [], [], 0
for f in ts.Factor.unique():
    labels.append((y, f, True)); y += 1
    for _, rr in ts[ts.Factor == f].iterrows():
        ypos.append(y); labels.append((y, f"   {rr.Level} (n = {rr.Ears})", False)); y += 1
    y += 0.4
ypos = np.array(ypos)
for k, c, off in [("Ridge", C[0], -0.17), ("MLP", C[1], 0.17)]:
    mu = ts[f"{k} vs NAL-NL2 mean"]
    ax.errorbar(mu, ypos + off, xerr=[mu - ts[f"{k} vs NAL-NL2 lo"], ts[f"{k} vs NAL-NL2 hi"] - mu],
                fmt="o", color=c, ms=4.5, elinewidth=1.4, capsize=0, label=k)
ax.axvline(0, color=INK, lw=0.8)
ax.text(-0.15, -0.9, "← better than NAL-NL2", color=MUTED, fontsize=8, va="center", ha="right")
ax.set_yticks([p for p, _, _ in labels], [t for _, t, _ in labels])
for tick, (_, _, hdr) in zip(ax.get_yticklabels(), labels):
    tick.set_fontweight("bold" if hdr else "normal"); tick.set_color(INK if hdr else MUTED)
ax.set_ylim(y, -1.6); ax.grid(axis="y", visible=False)
ax.set_xlabel("Change in MAE vs NAL-NL2 default (dB)\nwith 95% CI, patient-cluster bootstrap; negative = better")
ax.legend(loc="lower left", fontsize=8)
ax.set_title("Error reduction over NAL-NL2 by subgroup, main cohort", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_subgroup_improvement.png", dpi=300); plt.close(fig)

# Fig 7 — calibration of the per-ear mean adjustment (Ridge)
pa = (P["Ridge"] - NALv).mean(1)
fig, ax = plt.subplots(figsize=(4.8, 4.6))
ax.scatter(pa, true_mean_adj, s=10, color=C[0], alpha=0.45, edgecolors="none")
lim = [min(pa.min(), true_mean_adj.min()) - 1, max(pa.max(), true_mean_adj.max()) + 1]
ax.plot(lim, lim, color=MUTED, lw=1, ls="--"); ax.text(lim[1], lim[1], " identity", color=MUTED, fontsize=8, va="center", ha="right")
slope = t_cal[(t_cal.Model == "Ridge") & (t_cal.Target == "mean of 18")]["Calibration slope"].iloc[0]
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Predicted mean adjustment (dB)"); ax.set_ylabel("Observed mean adjustment (dB)")
ax.set_title(f"Ridge calibration, per ear (slope {slope:.2f})", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_calibration_ridge.png", dpi=300); plt.close(fig)

# Fig 8 — error by observed adjustment size
fig, ax = plt.subplots(figsize=(6.6, 3.8))
labels_bin = BIN_LABELS
xx = np.arange(len(labels_bin))
w = 0.2
for i, (k, c) in enumerate(zip(["NAL-NL2 default", "Mean adjustment", "Ridge", "MLP"], C)):
    ax.bar(xx + (i - 1.5) * w, t_bin[f"MAE {k}, dB"], width=w - 0.02, color=c, label=k)
ax.set_xticks(xx, [f"{l}\n(n = {n})" for l, n in zip(labels_bin, t_bin.ears)], fontsize=8)
ax.set_xlabel("Observed mean audiologist adjustment (dB)"); ax.set_ylabel("Mean absolute error (dB)")
ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig8_error_by_adjustment_size.png", dpi=300); plt.close(fig)
print(f"Saved {OUT}/stage6_evaluation.xlsx and figures 6-8")
