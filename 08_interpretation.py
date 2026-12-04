# =============================================================================
# Stage 8 — INTERPRETATION
#   8a Plausibility difference MLP vs Ridge with 95% CI (paired, patient-cluster
#      bootstrap) for the two checks where they differed in Stage 7
#   8b Grouped permutation importance, out-of-fold: for each outer fold the model
#      is fitted on the training ears and a whole feature GROUP is permuted
#      jointly in the test ears (rows shuffled together, so within-group
#      correlation is kept). Importance = increase in MAE (dB). 10 repeats.
#      Ridge and MLP (MLP refitted with the Stage-5 hyperparameters per fold).
#   8c Ridge standardised coefficients (fit on all main-cohort ears) for the
#      non-NAL features, per target.
# Caveat built into the design: NAL-NL2 defaults are themselves computed from
# the audiogram (and device/age), so the two groups share information; a
# combined "Audiogram + NAL-NL2" group is reported as well.
# =============================================================================
import os, sys, platform, random
import numpy as np
import pandas as pd
import sklearn, torch
import torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GridSearchCV

SEED = 42
def set_seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
set_seed(SEED); rng = np.random.default_rng(SEED)
print("Python", sys.version.split()[0], "| numpy", np.__version__, "| scikit-learn", sklearn.__version__,
      "| torch", torch.__version__, "|", platform.platform())
OUT = "stage8"; os.makedirs(OUT, exist_ok=True)

d = pd.read_csv("stage3/features.csv"); d = d[d.include_main].reset_index(drop=True)
ADJ = [c for c in d.columns if c.startswith("adj_")]
AUD = [c for c in d.columns if c.startswith("aud_")]
NAL = [c for c in d.columns if c.startswith("nal_")]
FEAT = [c for c in d.columns if c not in ADJ + AUD + ["ID", "fold", "include_main", "clark_grade"]]
assert len(FEAT) == 46
groups, folds = d.ID.to_numpy(), d.fold.to_numpy()
Xraw, Yadj, Yaud, NALv = d[FEAT].to_numpy(float), d[ADJ].to_numpy(np.float32), d[AUD].to_numpy(float), d[NAL].to_numpy(float)

def boot_diff(v, B=2000):
    s = pd.DataFrame({"v": v, "id": groups}).groupby("id")["v"].agg(["sum", "count"])
    su, cn = s["sum"].to_numpy(), s["count"].to_numpy(); n = len(s)
    idx = rng.integers(0, n, size=(B, n))
    return np.percentile(su[idx].sum(1) / cn[idx].sum(1), [2.5, 97.5])

# ----------------------------------------------------------------------------
# 8a Plausibility: MLP vs Ridge
# ----------------------------------------------------------------------------
o4, o5 = pd.read_csv("stage4/oof_predictions.csv"), pd.read_csv("stage5/oof_predictions_deep.csv")
Gr = np.rint(o4[[f"Ridge residual|{c}" for c in AUD]].to_numpy()).reshape(-1, 3, 6)
Gm = np.rint(o5[[f"MLP residual|{c}" for c in AUD]].to_numpy()).reshape(-1, 3, 6)
def c1(g): return ((g[:, 0] < g[:, 1]) | (g[:, 1] < g[:, 2])).any(1).astype(float)
def c3(g): return (g[:, 0:2] < 0).any((1, 2)).astype(float)
pl = []
for name, f in [("Gain rises with input level (C1)", c1), ("Negative gain at 50/65 dB input (C3)", c3)]:
    a, b = f(Gr), f(Gm); lo, hi = boot_diff(b - a)
    pl.append({"Check": name, "Ridge, % ears": round(100*a.mean(), 1), "MLP, % ears": round(100*b.mean(), 1),
               "MLP - Ridge, percentage points (95% CI)": f"{100*(b-a).mean():+.1f} ({100*lo:+.1f} to {100*hi:+.1f})"})
t_pl = pd.DataFrame(pl); print(t_pl.to_string(index=False))

# ----------------------------------------------------------------------------
# 8b Grouped permutation importance
# ----------------------------------------------------------------------------
GROUPS = {
    "Audiogram thresholds & shape": ["ac_250", "ac_500", "ac_1000", "ac_2000", "ac_4000", "ac_8000",
                                     "pta_3f", "pta_hf", "slope_hf_minus_lf", "max_octave_step"],
    "No-response flags": [c for c in FEAT if c.startswith("ac_nr_")],
    "Bone conduction / loss type": ["abg_max", "bc_missing", "conductive_component"],
    "NAL-NL2 default gains": NAL,
    "Device": ["dev_bte_power", "dev_other", "line_beat", "mychoice"],
    "Age & sex": ["age", "female"],
    "Ear & bilateral fitting": ["right_ear", "bilateral_fit"],
    "Prior hearing-aid use": ["prior_ha_use"],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(FEAT)
GROUPS["Audiogram + NAL-NL2 (combined)"] = GROUPS["Audiogram thresholds & shape"] + GROUPS["NAL-NL2 default gains"]
gidx = {g: [FEAT.index(c) for c in cols] for g, cols in GROUPS.items()}

class Net(nn.Module):
    def __init__(self, p, h, dr):
        super().__init__()
        self.deep = nn.Sequential(nn.Linear(p, h), nn.ReLU(), nn.Dropout(dr), nn.Linear(h, h), nn.ReLU(),
                                  nn.Dropout(dr), nn.Linear(h, 18))
    def forward(self, x): return self.deep(x)

def fit_mlp(Xtr, Ytr, h, dr, wd, epochs, seed):
    set_seed(seed); net = Net(Xtr.shape[1], h, dr)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ytr); lf = nn.L1Loss()
    for _ in range(epochs):
        net.train(); opt.zero_grad(); lf(net(xt), yt).backward(); opt.step()
    net.eval(); return net

hp = pd.read_excel("stage5/stage5_deep_models.xlsx", sheet_name="Chosen hyperparameters")
hp = hp[hp.model == "MLP residual"].set_index("fold")
N_REP, N_SEEDS = 10, 5
imp = []
for k in range(5):
    tr, te = folds != k, folds == k
    pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(Xraw[tr])
    Xtr, Xte = pre.transform(Xraw[tr]), pre.transform(Xraw[te])
    ridge = GridSearchCV(Ridge(), {"alpha": np.logspace(-2, 3, 11)}, cv=GroupKFold(4),
                         scoring="neg_mean_absolute_error").fit(Xtr, Yadj[tr], groups=groups[tr])
    h = hp.loc[k]
    nets = [fit_mlp(Xtr, Yadj[tr], int(h.hidden), float(h.dropout), float(h.wd), int(h.epochs_refit), SEED + 100*s)
            for s in range(N_SEEDS)]
    def mlp_pred(X):
        with torch.no_grad():
            t = torch.tensor(X, dtype=torch.float32); return np.mean([n(t).numpy() for n in nets], 0)
    models = {"Ridge": ridge.predict, "MLP": mlp_pred}
    for mname, pf in models.items():
        base = np.abs(NALv[te] + pf(Xte) - Yaud[te]).mean()
        for g, cols in gidx.items():
            for r in range(N_REP):
                Xp = Xte.copy(); perm = rng.permutation(te.sum())
                Xp[:, cols] = Xte[perm][:, cols]
                imp.append({"fold": k, "model": mname, "group": g, "rep": r,
                            "MAE increase, dB": np.abs(NALv[te] + pf(Xp) - Yaud[te]).mean() - base})
    print(f"  fold {k} done")
imp = pd.DataFrame(imp)
fold_level = imp.groupby(["model", "group", "fold"])["MAE increase, dB"].mean().reset_index()
t_imp = fold_level.groupby(["group", "model"])["MAE increase, dB"].agg(
    mean="mean", min_over_folds="min", max_over_folds="max").round(2).unstack("model")
t_imp.columns = [f"{m} {s}" for s, m in t_imp.columns]
t_imp = t_imp.sort_values("Ridge mean", ascending=False)
print(t_imp.to_string())

# ----------------------------------------------------------------------------
# 8c Ridge standardised coefficients (non-NAL features)
# ----------------------------------------------------------------------------
pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(Xraw)
rr = GridSearchCV(Ridge(), {"alpha": np.logspace(-2, 3, 11)}, cv=GroupKFold(5),
                  scoring="neg_mean_absolute_error").fit(pre.transform(Xraw), Yadj, groups=groups)
coef = pd.DataFrame(rr.best_estimator_.coef_.T, index=FEAT, columns=[c.replace("adj_", "") for c in ADJ])
coef_non_nal = coef.loc[[f for f in FEAT if not f.startswith("nal_")]].round(2)
coef_non_nal["mean |coef|"] = coef_non_nal.abs().mean(1).round(2)
coef_non_nal = coef_non_nal.sort_values("mean |coef|", ascending=False)
print(f"Ridge alpha (all ears): {rr.best_params_['alpha']}")
print(coef_non_nal["mean |coef|"].head(12).to_string())

with pd.ExcelWriter(f"{OUT}/stage8_interpretation.xlsx") as xw:
    t_pl.to_excel(xw, sheet_name="8a Plausibility MLP vs Ridge", index=False)
    t_imp.to_excel(xw, sheet_name="8b Permutation importance")
    fold_level.to_excel(xw, sheet_name="8b Importance per fold", index=False)
    coef_non_nal.to_excel(xw, sheet_name="8c Ridge std coefficients")
    coef.loc[NAL].round(2).to_excel(xw, sheet_name="8c Ridge coef NAL inputs")

# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
INK, MUTED, GRID, AXIS = "#0b0b0b", "#5c5c5c", "#e7e7e7", "#c2c2c2"
C = ["#257de0", "#f47230"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False})
order = t_imp.index.tolist()[::-1]
fig, ax = plt.subplots(figsize=(6.6, 4.4))
y = np.arange(len(order))
for i, (m, c) in enumerate(zip(["Ridge", "MLP"], C)):
    mu = t_imp.loc[order, f"{m} mean"]; lo = t_imp.loc[order, f"{m} min_over_folds"]; hi = t_imp.loc[order, f"{m} max_over_folds"]
    ax.barh(y + (0.2 if i == 0 else -0.2), mu, height=0.36, color=c, label=m)
    ax.errorbar(mu, y + (0.2 if i == 0 else -0.2), xerr=[mu - lo, hi - mu], fmt="none", ecolor=INK, elinewidth=0.8)
ax.set_yticks(y, order); ax.grid(axis="y", visible=False)
ax.set_xlabel("Increase in MAE when the group is permuted (dB)\nbar = mean of 5 folds, line = range over folds")
ax.legend(loc="lower right", fontsize=8)
ax.set_title("Grouped permutation importance, out-of-fold", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/fig9_permutation_importance.png", dpi=300); plt.close(fig)

top = coef_non_nal.drop(columns="mean |coef|").head(12)
cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f5a3a3", "#c0282b"])
v = np.abs(top.to_numpy()).max()
fig, ax = plt.subplots(figsize=(9, 4.6))
im = ax.imshow(top.to_numpy(), cmap=cmap, vmin=-v, vmax=v, aspect="auto")
ax.set_xticks(range(18), [c.replace("_", "/").replace("K", "k") for c in top.columns], rotation=60, ha="right", fontsize=7)
ax.set_yticks(range(len(top)), top.index, fontsize=8); ax.grid(False)
for i in range(top.shape[0]):
    for j in range(top.shape[1]):
        if abs(top.iat[i, j]) >= 0.4 * v:
            ax.text(j, i, f"{top.iat[i, j]:.1f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(top.iat[i, j]) >= 0.75 * v else INK)
ax.set_xlabel("Adjustment target (input level dB SPL / band Hz)")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("dB per 1 SD of feature", fontsize=8)
ax.set_title("Ridge standardised coefficients, 12 strongest non-NAL features (NAL-NL2 inputs held in model)",
             loc="left", fontsize=9, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/fig10_ridge_coefficients.png", dpi=300); plt.close(fig)
print(f"Saved {OUT}/stage8_interpretation.xlsx and figures 9-10")
