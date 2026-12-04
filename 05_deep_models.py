# =============================================================================
# Stage 5 — DEEP MODELS (main cohort, same 5 patient-grouped folds as Stage 4)
#
# Formulation: residual (predict the 18 audiologist adjustments, add back NAL-NL2).
# Features   : the same 46 Stage-3 features used by the baselines.
# Models
#   MLP        multi-output MLP, 18 outputs trained jointly, L1 loss (= MAE)
#   Wide&Deep  linear "wide" path + MLP "deep" path summed: the network can only
#              add non-linear structure on top of a ridge-like linear model
# Protocol per outer fold (no information from the test patients is used):
#   1. Impute (median) and scale fitted on the outer-training ears only.
#   2. Inner model selection: 20% of TRAINING patients held out (grouped);
#      small grid over width, dropout, weight decay; early stopping on that split.
#   3. Refit the chosen configuration on all training ears for the selected
#      number of epochs, 5 random seeds, average the 5 predictions (ensemble).
# Comparison with Ridge residual (Stage 4) uses paired per-ear errors and a
# patient-cluster bootstrap for the 95% CI of the MAE difference.
# =============================================================================
import os, sys, platform, random, time, itertools
import numpy as np
import pandas as pd
import sklearn, torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit

SEED = int(os.environ.get("SEED", 42))          # repeated-seed runs: SEED=1 python ...
SFX = "" if SEED == 42 else f"_seed{SEED}"
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
set_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))
rng = np.random.default_rng(SEED)
print("Python", sys.version.split()[0], "| numpy", np.__version__, "| scikit-learn", sklearn.__version__,
      "| torch", torch.__version__, "|", platform.platform())

OUT = "stage5" + SFX; os.makedirs(OUT, exist_ok=True)
d = pd.read_csv("stage3/features.csv")
d = d[d.include_main].reset_index(drop=True)
ADJ = [c for c in d.columns if c.startswith("adj_")]
AUD = [c for c in d.columns if c.startswith("aud_")]
NAL = [c for c in d.columns if c.startswith("nal_")]
FEAT = [c for c in d.columns if c not in ADJ + AUD + ["ID", "fold", "include_main", "clark_grade"]]
assert len(FEAT) == 46 and not [c for c in FEAT if c.startswith(("adj_", "aud_"))]
print(f"Features: {len(FEAT)} | targets: 18 residual adjustments (dB) | ears {len(d)}, patients {d.ID.nunique()}")

Xraw, Yadj, Yaud, NALv = d[FEAT].to_numpy(float), d[ADJ].to_numpy(np.float32), d[AUD].to_numpy(float), d[NAL].to_numpy(float)
groups, folds = d.ID.to_numpy(), d.fold.to_numpy()

# ----------------------------------------------------------------------------
class Net(nn.Module):
    def __init__(self, p, hidden, dropout, wide):
        super().__init__()
        self.deep = nn.Sequential(nn.Linear(p, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 18))
        self.wide = nn.Linear(p, 18) if wide else None
    def forward(self, x):
        out = self.deep(x)
        return out + self.wide(x) if self.wide is not None else out

def train(Xtr, Ytr, cfg, seed, Xva=None, Yva=None, epochs=None, max_epochs=1500, patience=100):
    """Full-batch Adam with L1 loss. With a validation set: early stopping, returns best epoch.
    Without: trains for exactly `epochs` and returns the model."""
    set_seed(seed)
    net = Net(Xtr.shape[1], cfg["hidden"], cfg["dropout"], cfg["wide"])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=cfg["wd"])
    xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ytr)
    loss_fn = nn.L1Loss()
    if Xva is not None:
        xv, yv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(Yva)
        best, best_ep, wait = np.inf, 0, 0
        for ep in range(1, max_epochs + 1):
            net.train(); opt.zero_grad(); loss_fn(net(xt), yt).backward(); opt.step()
            net.eval()
            with torch.no_grad(): v = loss_fn(net(xv), yv).item()
            if v < best - 1e-4: best, best_ep, wait = v, ep, 0
            else:
                wait += 1
                if wait > patience: break
        return best, best_ep
    for ep in range(epochs):
        net.train(); opt.zero_grad(); loss_fn(net(xt), yt).backward(); opt.step()
    net.eval(); return net

GRID = [dict(hidden=h, dropout=dr, wd=wd) for h, dr, wd in itertools.product([32, 64], [0.1, 0.3], [1e-4, 1e-2])]
MODELS = {"MLP residual": False, "Wide&Deep residual": True}
N_SEEDS = 5

pred = {m: np.zeros_like(Yaud) for m in MODELS}
chosen = []
t0 = time.time()
for k in range(5):
    tr, te = folds != k, folds == k
    imp = SimpleImputer(strategy="median").fit(Xraw[tr])
    sc = StandardScaler().fit(imp.transform(Xraw[tr]))
    Xtr, Xte = sc.transform(imp.transform(Xraw[tr])), sc.transform(imp.transform(Xraw[te]))
    Ytr = Yadj[tr]
    itr, iva = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED + k)
                    .split(Xtr, Ytr, groups[tr]))
    for mname, wide in MODELS.items():
        res = []
        for cfg in GRID:
            c = {**cfg, "wide": wide}
            v, ep = train(Xtr[itr], Ytr[itr], c, SEED, Xtr[iva], Ytr[iva])
            res.append((v, ep, c))
        v, ep, c = min(res, key=lambda r: r[0])
        ep_full = int(round(ep * 1.25))          # more data in the refit -> slightly longer training
        chosen.append({"fold": k, "model": mname, **{kk: c[kk] for kk in ("hidden", "dropout", "wd")},
                       "inner_val_MAE_dB": round(v, 3), "epochs_refit": ep_full})
        P = np.zeros((te.sum(), 18))
        for s in range(N_SEEDS):
            net = train(Xtr, Ytr, c, SEED + 100 * s, epochs=ep_full)
            with torch.no_grad(): P += net(torch.tensor(Xte, dtype=torch.float32)).numpy()
        pred[mname][te] = NALv[te] + P / N_SEEDS
    print(f"  fold {k} done ({time.time()-t0:.0f}s)")

# ----------------------------------------------------------------------------
# Compare with Stage 4 baselines on identical ears and folds
# ----------------------------------------------------------------------------
oof = pd.read_csv("stage4/oof_predictions.csv")
assert (oof.ID.to_numpy() == d.ID.to_numpy()).all() and (oof.fold.to_numpy() == folds).all()
for base in ["B0 NAL-NL2 default", "B1 Mean adjustment", "Ridge residual", "GBM residual"]:
    pred = {base: oof[[f"{base}|{c}" for c in AUD]].to_numpy(), **pred}

def boot_ci(ear_values, B=2000):
    s = pd.DataFrame({"v": ear_values, "id": groups}).groupby("id")["v"].agg(["sum", "count"])
    su, cn = s["sum"].to_numpy(), s["count"].to_numpy(); n = len(s)
    idx = rng.integers(0, n, size=(B, n))
    return np.percentile(su[idx].sum(1) / cn[idx].sum(1), [2.5, 97.5])

ear = {m: np.abs(P - Yaud).mean(1) for m, P in pred.items()}
rows = []
order = ["B0 NAL-NL2 default", "B1 Mean adjustment", "Ridge residual", "GBM residual", *MODELS]
for m in order:
    E = pred[m] - Yaud
    lo, hi = boot_ci(ear[m])
    r = {"Model": m, "MAE, dB": round(np.abs(E).mean(), 2), "MAE 95% CI": f"{lo:.2f}-{hi:.2f}",
         "RMSE, dB": round(np.sqrt((E**2).mean()), 2),
         "Within +/-3 dB": f"{100*(np.abs(E) <= 3).mean():.1f}%",
         "Within +/-5 dB": f"{100*(np.abs(E) <= 5).mean():.1f}%"}
    for ref in ["B0 NAL-NL2 default", "Ridge residual"]:
        diff = ear[m] - ear[ref]; a, b = boot_ci(diff)
        r[f"MAE change vs {ref.split()[0] if ref.startswith('B0') else 'Ridge'}, dB (95% CI)"] = \
            f"{diff.mean():+.2f} ({a:+.2f} to {b:+.2f})"
    r["Ears better than Ridge"] = f"{100*(ear[m] < ear['Ridge residual']).mean():.1f}%"
    rows.append(r)
summary = pd.DataFrame(rows)
pt = pd.DataFrame({m: np.abs(pred[m] - Yaud).mean(0).round(2) for m in order},
                  index=[c.replace("aud_", "") for c in AUD]); pt.index.name = "Target (level_band)"
fold_mae = pd.DataFrame({m: [np.abs(pred[m][folds == k] - Yaud[folds == k]).mean().round(2) for k in range(5)]
                         for m in order}, index=[f"fold {k}" for k in range(5)])
with pd.ExcelWriter(f"{OUT}/stage5_deep_models.xlsx") as xw:
    summary.to_excel(xw, sheet_name="Summary", index=False)
    pt.to_excel(xw, sheet_name="MAE per target")
    fold_mae.to_excel(xw, sheet_name="MAE per fold")
    pd.DataFrame(chosen).to_excel(xw, sheet_name="Chosen hyperparameters", index=False)
o = d[["ID", "fold"]].copy()
for m in MODELS:
    for j, c in enumerate(AUD): o[f"{m}|{c}"] = pred[m][:, j]
o.to_csv(f"{OUT}/oof_predictions_deep.csv", index=False)

pd.set_option("display.width", 250)
print(summary.to_string(index=False)); print(fold_mae.to_string()); print(pd.DataFrame(chosen).to_string(index=False))
