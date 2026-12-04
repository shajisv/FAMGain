# =============================================================================
# Stage 9 — NOVEL MODEL: FAMGain-Net
#           Frequency-Aligned Monotone Gain Network
#
# Motivation from Stages 4-8
#   * Adjustments follow the audiogram frequency by frequency (Stage 8), but a
#     generic MLP has to discover which threshold belongs to which band.
#   * Ridge and MLP break the input-level order (G50 >= G65 >= G80) in 15% and
#     6% of ears (Stage 7); audiologists in 1%. Earlier work found that fixing
#     this AFTER prediction costs accuracy.
#
# Design (two structural ideas; neither is a post-hoc correction)
#   1. Frequency alignment. For every fitting band, the audiogram is
#      interpolated (log-frequency) at the band centre, and a band-local feature
#      vector is built: local threshold, the two bracketing thresholds, local
#      slope, their no-response flags, and that band's three NAL-NL2 gains.
#      ONE band head with shared weights (plus a learned band embedding and a
#      patient context vector) predicts all six bands.
#   2. Level monotonicity by construction. The head outputs, per band,
#        a   = adjustment at 65 dB SPL
#        u50 = change to the NAL-NL2 50-65 dB level difference
#        u80 = change to the NAL-NL2 65-80 dB level difference
#      and gains are assembled as
#        G65 = NAL65 + a
#        G50 = G65 + softplus(isp(NAL50 - NAL65) + u50)
#        G80 = G65 - softplus(isp(NAL65 - NAL80) + u80)
#      (isp = inverse softplus, differences floored at 0.5 dB). Hence
#      G50 >= G65 >= G80 always holds, also after rounding to 1 dB, because
#      rounding is monotone. With u = 0 the NAL-NL2 compression is kept.
#   3. A linear "wide" path from all 46 features to a (per band), so the model
#      contains a ridge-like solution and only adds structure on top of it.
#
# Ablations (same protocol): FAMGain without monotone assembly (head outputs 3
# free adjustments), and FAMGain without frequency alignment (global MLP head with
# monotone assembly).
# Protocol identical to Stage 5: same 46 features, same 5 patient-grouped
# folds, preprocessing fitted in the training fold, inner grouped 20%
# validation for a small grid + early stopping, refit at 1.25x epochs,
# 5-seed ensemble. L1 loss on the 18 gains (dB).
# =============================================================================
import os, sys, platform, random, time, itertools
import numpy as np
import pandas as pd
import sklearn, torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit

SEED = int(os.environ.get("SEED", 42))          # repeated-seed runs: SEED=1 python ...
SFX = "" if SEED == 42 else f"_seed{SEED}"
def set_seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
set_seed(SEED); rng = np.random.default_rng(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))
print("Python", sys.version.split()[0], "| numpy", np.__version__, "| scikit-learn", sklearn.__version__,
      "| torch", torch.__version__, "|", platform.platform())
OUT = "stage9" + SFX; os.makedirs(OUT, exist_ok=True)

d = pd.read_csv("stage3/features.csv"); d = d[d.include_main].reset_index(drop=True)
ADJ = [c for c in d.columns if c.startswith("adj_")]
AUD = [c for c in d.columns if c.startswith("aud_")]
NAL = [c for c in d.columns if c.startswith("nal_")]
FEAT = [c for c in d.columns if c not in ADJ + AUD + ["ID", "fold", "include_main", "clark_grade"]]
assert len(FEAT) == 46 and not [c for c in FEAT if c.startswith(("adj_", "aud_"))]
groups, folds = d.ID.to_numpy(), d.fold.to_numpy()
Yaud = d[AUD].to_numpy(np.float32); NALv = d[NAL].to_numpy(np.float32)
print(f"Features: {len(FEAT)} global + band-local | targets: 18 audiologist gains (dB) | ears {len(d)}, patients {d.ID.nunique()}")

# ----------------------------------------------------------------------------
# Band-local features (deterministic per ear; scaled inside the fold)
# ----------------------------------------------------------------------------
AF = np.array([250, 500, 1000, 2000, 4000, 8000.]); AFH = ["250", "500", "1000", "2000", "4000", "8000"]
BF = np.array([310, 850, 1500, 2500, 3600, 6700.])
AC = d[[f"ac_{h}" for h in AFH]].to_numpy(float)
NRF = d[[f"ac_nr_{h}" for h in AFH]].to_numpy(float)
la, lb = np.log2(AF), np.log2(BF)
band_feats = []
for j, f in enumerate(lb):
    i = int(np.clip(np.searchsorted(la, f) - 1, 0, 4))           # bracketing audiometric pair i, i+1
    w = (f - la[i]) / (la[i + 1] - la[i])
    local = (1 - w) * AC[:, i] + w * AC[:, i + 1]
    slope = AC[:, i + 1] - AC[:, i]
    nal = NALv[:, [j, 6 + j, 12 + j]]
    band_feats.append(np.column_stack([local, AC[:, i], AC[:, i + 1], slope, NRF[:, i], NRF[:, i + 1],
                                       nal, nal[:, 0] - nal[:, 1], nal[:, 1] - nal[:, 2]]))
BAND = np.stack(band_feats, axis=1).astype(float)              # ears x 6 bands x 11
NB_F = BAND.shape[2]
Xg_raw = d[FEAT].to_numpy(float)

def isp(x):  # inverse softplus
    return x + torch.log(-torch.expm1(-x))

# ----------------------------------------------------------------------------
class FAMGain(nn.Module):
    def __init__(self, p, h, dr, aligned=True, monotone=True, ctx=16, emb=6):
        super().__init__()
        self.aligned, self.monotone = aligned, monotone
        self.ctx = nn.Sequential(nn.Linear(p, h), nn.ReLU(), nn.Dropout(dr), nn.Linear(h, ctx), nn.ReLU())
        if aligned:
            self.emb = nn.Embedding(6, emb)
            self.head = nn.Sequential(nn.Linear(NB_F + ctx + emb, h), nn.ReLU(), nn.Dropout(dr),
                                      nn.Linear(h, h), nn.ReLU(), nn.Dropout(dr), nn.Linear(h, 3))
        else:
            self.head = nn.Sequential(nn.Linear(ctx + p, h), nn.ReLU(), nn.Dropout(dr),
                                      nn.Linear(h, h), nn.ReLU(), nn.Dropout(dr), nn.Linear(h, 18))
        self.wide = nn.Linear(p, 6)
        for m in (self.head[-1],):                                 # start at the NAL-NL2 solution
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, xg, xb, nal):
        n = xg.shape[0]; c = self.ctx(xg)
        if self.aligned:
            e = self.emb.weight.unsqueeze(0).expand(n, -1, -1)
            z = self.head(torch.cat([xb, c.unsqueeze(1).expand(-1, 6, -1), e], dim=2))      # n x 6 x 3
        else:
            z = self.head(torch.cat([c, xg], 1)).view(n, 3, 6).transpose(1, 2)              # n x 6 x 3
        a = z[..., 0] + self.wide(xg)
        n50, n65, n80 = nal[:, 0:6], nal[:, 6:12], nal[:, 12:18]
        if self.monotone:
            g65 = n65 + a
            g50 = g65 + F.softplus(isp((n50 - n65).clamp(min=0.5)) + z[..., 1])
            g80 = g65 - F.softplus(isp((n65 - n80).clamp(min=0.5)) + z[..., 2])
        else:
            g50, g65, g80 = n50 + a + z[..., 1], n65 + a, n80 + a + z[..., 2]
        return torch.cat([g50, g65, g80], 1)

def train(tr_data, cfg, seed, va_data=None, epochs=None, max_epochs=2000, patience=120):
    set_seed(seed)
    xg, xb, nal, y = [torch.tensor(a, dtype=torch.float32) for a in tr_data]
    net = FAMGain(xg.shape[1], cfg["hidden"], cfg["dropout"], cfg["aligned"], cfg["monotone"])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=cfg["wd"]); lf = nn.L1Loss()
    if va_data is not None:
        vg, vb, vn, vy = [torch.tensor(a, dtype=torch.float32) for a in va_data]
        best, best_ep, wait = np.inf, 0, 0
        for ep in range(1, max_epochs + 1):
            net.train(); opt.zero_grad(); lf(net(xg, xb, nal), y).backward(); opt.step()
            net.eval()
            with torch.no_grad(): v = lf(net(vg, vb, vn), vy).item()
            if v < best - 1e-4: best, best_ep, wait = v, ep, 0
            else:
                wait += 1
                if wait > patience: break
        return best, best_ep
    for _ in range(epochs):
        net.train(); opt.zero_grad(); lf(net(xg, xb, nal), y).backward(); opt.step()
    net.eval(); return net

VARIANTS = {"FAMGain-Net": dict(aligned=True, monotone=True),
            "FAMGain without monotone assembly": dict(aligned=True, monotone=False),
            "FAMGain without frequency alignment": dict(aligned=False, monotone=True)}
GRID = [dict(hidden=h, dropout=dr, wd=wd) for h, dr, wd in itertools.product([32, 64], [0.1, 0.3], [1e-4, 1e-2])]
N_SEEDS = 5
pred = {v: np.zeros_like(Yaud, dtype=float) for v in VARIANTS}
chosen, t0 = [], time.time()
for k in range(5):
    tr, te = folds != k, folds == k
    imp = SimpleImputer(strategy="median").fit(Xg_raw[tr]); sg = StandardScaler().fit(imp.transform(Xg_raw[tr]))
    Xg_tr, Xg_te = sg.transform(imp.transform(Xg_raw[tr])), sg.transform(imp.transform(Xg_raw[te]))
    flat = BAND[tr].reshape(-1, NB_F); mu, sd = flat.mean(0), flat.std(0) + 1e-6   # shared across bands
    Xb_tr, Xb_te = (BAND[tr] - mu) / sd, (BAND[te] - mu) / sd
    itr, iva = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED + k).split(Xg_tr, groups=groups[tr]))
    TR = (Xg_tr, Xb_tr, NALv[tr], Yaud[tr])
    for vname, flags in VARIANTS.items():
        res = []
        for cfg in GRID:
            c = {**cfg, **flags}
            v, ep = train(tuple(a[itr] for a in TR), c, SEED, va_data=tuple(a[iva] for a in TR))
            res.append((v, ep, c))
        v, ep, c = min(res, key=lambda r: r[0]); ep_full = int(round(ep * 1.25))
        chosen.append({"fold": k, "model": vname, "hidden": c["hidden"], "dropout": c["dropout"], "wd": c["wd"],
                       "inner_val_MAE_dB": round(v, 3), "epochs_refit": ep_full})
        P = np.zeros((te.sum(), 18))
        for s in range(N_SEEDS):
            net = train(TR, c, SEED + 100 * s, epochs=ep_full)
            with torch.no_grad():
                P += net(*[torch.tensor(a, dtype=torch.float32) for a in (Xg_te, Xb_te, NALv[te])]).numpy()
        pred[vname][te] = P / N_SEEDS
    print(f"  fold {k} done ({time.time()-t0:.0f}s)", flush=True)

# ----------------------------------------------------------------------------
# Evaluation against Stage 4/5 out-of-fold predictions (same ears, same folds)
# ----------------------------------------------------------------------------
o4, o5 = pd.read_csv("stage4/oof_predictions.csv"), pd.read_csv(f"stage5{SFX}/oof_predictions_deep.csv")
assert (o4.ID.to_numpy() == groups).all() and (o5.ID.to_numpy() == groups).all()
ALL = {"NAL-NL2 default": NALv.astype(float),
       "Ridge": o4[[f"Ridge residual|{c}" for c in AUD]].to_numpy(),
       "MLP": o5[[f"MLP residual|{c}" for c in AUD]].to_numpy(), **pred}
Y = Yaud.astype(float)

def boot(v, B=2000):
    s = pd.DataFrame({"v": v, "id": groups}).groupby("id")["v"].agg(["sum", "count"])
    su, cn = s["sum"].to_numpy(), s["count"].to_numpy(); n = len(s)
    idx = rng.integers(0, n, size=(B, n)); return np.percentile(su[idx].sum(1) / cn[idx].sum(1), [2.5, 97.5])

def plaus(G):
    g = np.rint(G).reshape(-1, 3, 6)
    return {"level": ((g[:, 0] < g[:, 1]) | (g[:, 1] < g[:, 2])).any(1).astype(float),
            "expansion": ((30.0 / (30.0 + g[:, 2] - g[:, 0])) < 1).any(1).astype(float),
            "negative": (g[:, 0:2] < 0).any((1, 2)).astype(float)}

ear = {m: np.abs(P - Y).mean(1) for m, P in ALL.items()}
pl = {m: plaus(P) for m, P in ALL.items()}
rows = []
for m, P in ALL.items():
    E = P - Y; lo, hi = boot(ear[m])
    r = {"Model": m, "MAE, dB": round(np.abs(E).mean(), 2), "MAE 95% CI": f"{lo:.2f}-{hi:.2f}",
         "RMSE, dB": round(np.sqrt((E ** 2).mean()), 2), "Within +/-5 dB": f"{100*(np.abs(E) <= 5).mean():.1f}%"}
    for ref in ["Ridge", "MLP"]:
        dd = ear[m] - ear[ref]; a, b = boot(dd)
        r[f"MAE vs {ref}, dB (95% CI)"] = f"{dd.mean():+.2f} ({a:+.2f} to {b:+.2f})"
    for key, lab in [("level", "Level-order violation"), ("expansion", "Expansion CR<1"), ("negative", "Negative gain 50/65")]:
        r[f"{lab}, % ears"] = round(100 * pl[m][key].mean(), 1)
    dd = pl[m]["level"] - pl["MLP"]["level"]; a, b = boot(dd)
    r["Level-order vs MLP, pp (95% CI)"] = f"{100*dd.mean():+.1f} ({100*a:+.1f} to {100*b:+.1f})"
    rows.append(r)
summary = pd.DataFrame(rows)

clark = d.clark_grade.astype(str).to_numpy()
sub = pd.DataFrame({m: [round(ear[m][clark == g].mean(), 2) for g in ["Mild", "Moderate", "Moderately severe", "Severe", "Profound"]]
                    for m in ALL}, index=["Mild", "Moderate", "Moderately severe", "Severe", "Profound"])
sub.insert(0, "Ears", [(clark == g).sum() for g in sub.index]); sub.index.name = "Clark grade (MAE, dB)"
pt = pd.DataFrame({m: np.abs(P - Y).mean(0).round(2) for m, P in ALL.items()}, index=[c.replace("aud_", "") for c in AUD])
fold_mae = pd.DataFrame({m: [np.abs(P[folds == k] - Y[folds == k]).mean().round(2) for k in range(5)] for m, P in ALL.items()},
                        index=[f"fold {k}" for k in range(5)])

with pd.ExcelWriter(f"{OUT}/stage9_famgain_net.xlsx") as xw:
    summary.to_excel(xw, sheet_name="Summary", index=False)
    sub.to_excel(xw, sheet_name="By Clark grade")
    pt.to_excel(xw, sheet_name="MAE per target")
    fold_mae.to_excel(xw, sheet_name="MAE per fold")
    pd.DataFrame(chosen).to_excel(xw, sheet_name="Chosen hyperparameters", index=False)
o = d[["ID", "fold"]].copy()
for m in VARIANTS:
    for j, c in enumerate(AUD): o[f"{m}|{c}"] = pred[m][:, j]
o.to_csv(f"{OUT}/oof_predictions_famgain.csv", index=False)

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
print(summary.to_string(index=False)); print(sub.to_string()); print(fold_mae.to_string())
print(pd.DataFrame(chosen).to_string(index=False))
