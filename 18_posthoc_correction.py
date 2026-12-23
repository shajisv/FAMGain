# =============================================================================
# Stage 18 — BUILT-IN MONOTONE ASSEMBLY vs POST-HOC CORRECTION
#
# Question raised by the IJA editor: the level order of FAMGain-Net is
# "guaranteed by design". The obvious alternative is to train any unconstrained
# model and repair its predictions afterwards. This stage tests whether the
# built-in assembly does anything that a post-hoc repair does not.
#
# Uses the out-of-fold predictions that stages 4, 5 and 9 already saved
# (same files as stage 13). Nothing is re-trained.
#
# Post-hoc repairs, applied to each ear and band (the three levels 50/65/80):
#   ISO       least-squares isotonic projection onto G50 >= G65 >= G80
#             (pool-adjacent-violators; exact closed form for 3 points)
#   ISO+CLIP  ISO, then negative gains raised to 0 dB (keeps the order)
#
# Models repaired: Ridge, Gradient boosting, MLP, Wide&Deep and
# "FAMGain without monotone assembly" (the same network trained without the
# assembly: the like-for-like comparison).
#
# Outputs (stage18/stage18_posthoc_correction.xlsx):
#   A  MAE before and after each repair, change with patient-cluster 95% CI
#   B  Plausibility after repair (level order, expansion, negative gain)
#   C  Head-to-head: FAMGain-Net vs each repaired model (difference, 95% CI,
#      bootstrap p, TOST at the same +/-0.25 dB margin as stage 13)
#   D  How much the repair moved the predictions
#
# Unit of inference = patient (cluster bootstrap, B = 2000, seed 42).
# Neural models: per-ear errors averaged over the 5 seed runs, as in stage 13.
# =============================================================================
import os, sys, platform
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)
B = 2000
MARGIN = 0.25            # dB, the same equivalence margin as stage 13
SEEDS = [42, 1, 2, 3, 4]
print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "|", platform.platform())
OUT = "stage18"; os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- data
d = pd.read_csv("stage3/features.csv"); d = d[d.include_main].reset_index(drop=True)
AUD = [c for c in d.columns if c.startswith("aud_")]          # 18 targets: 3 levels x 6 bands
Y = d[AUD].to_numpy(float); ids = d.ID.to_numpy()
print(f"ears {len(d)}, patients {d.ID.nunique()}")

def load(path, label):
    o = pd.read_csv(path)
    assert (o.ID.to_numpy() == ids).all(), f"ear order differs in {path}"
    return o[[f"{label}|{c}" for c in AUD]].to_numpy(float)

o4 = pd.read_csv("stage4/oof_predictions.csv"); assert (o4.ID.to_numpy() == ids).all()
FIXED = {"Ridge": o4[[f"Ridge residual|{c}" for c in AUD]].to_numpy(float),
         "Gradient boosting": o4[[f"GBM residual|{c}" for c in AUD]].to_numpy(float)}
NEURAL = {"MLP": ("stage5{}/oof_predictions_deep.csv", "MLP residual"),
          "Wide&Deep": ("stage5{}/oof_predictions_deep.csv", "Wide&Deep residual"),
          "FAMGain without monotone assembly": ("stage9{}/oof_predictions_famgain.csv", "FAMGain without monotone assembly"),
          "FAMGain-Net": ("stage9{}/oof_predictions_famgain.csv", "FAMGain-Net")}
avail = [s for s in SEEDS if os.path.exists("stage9{}/oof_predictions_famgain.csv".format("" if s == 42 else f"_seed{s}"))]
if len(avail) < len(SEEDS):
    print(f"WARNING: only seeds {avail} found; run the seed loop for all 5 seeds before reporting.")
P = {m: {s: load(t.format("" if s == 42 else f"_seed{s}"), lab) for s in avail} for m, (t, lab) in NEURAL.items()}
print("seeds used:", avail)

# ---------------------------------------------------------------- repairs
def iso3(G):
    """Least-squares projection of each (50, 65, 80) triple onto non-increasing order.
    Closed form of isotonic regression: y_i = min_{s<=i} max_{t>=i} mean(x[s..t]),
    applied to -x (non-decreasing) and negated back. Exact for 3 points."""
    g = G.reshape(-1, 3, 6).transpose(0, 2, 1)            # ears x bands x levels
    x = -g
    m = {}
    for s in range(3):
        for t in range(s, 3):
            m[(s, t)] = x[..., s:t + 1].mean(-1)
    y = np.empty_like(x)
    for i in range(3):
        cand = [np.min(np.stack([m[(s, t)] for t in range(i, 3)]), axis=0) for s in range(0, i + 1)]
        y[..., i] = np.max(np.stack(cand), axis=0)
    return (-y).transpose(0, 2, 1).reshape(G.shape)

def iso_clip(G):
    return np.maximum(iso3(G), 0.0)                      # max(.,0) is monotone, so the order is kept

# self-check against brute force on random data
_t = rng.normal(0, 5, size=(200, 18))
_r = iso3(_t).reshape(-1, 3, 6)
assert (np.diff(_r, axis=1) <= 1e-9).all(), "iso3 order check failed"
try:
    from sklearn.isotonic import IsotonicRegression
    _ir = IsotonicRegression(increasing=False)
    _tt = _t.reshape(-1, 3, 6)
    _ref = np.array([[_ir.fit_transform([0, 1, 2], _tt[e, :, b]) for b in range(6)] for e in range(len(_tt))])
    assert np.allclose(_ref.transpose(0, 2, 1), _r, atol=1e-9), "iso3 differs from sklearn"
    print("iso3 matches sklearn IsotonicRegression on 200 random ears")
except ImportError:
    print("sklearn not available; order check only")

REPAIRS = {"none": lambda G: G, "ISO": iso3, "ISO+CLIP": iso_clip}

# ---------------------------------------------------------------- plausibility flags (same as stage 13)
def flags(G):
    g = np.rint(G).reshape(-1, 3, 6)
    return {"Level-order violation": ((g[:, 0] < g[:, 1]) | (g[:, 1] < g[:, 2])).any(1),
            "Expansion (CR < 1)": (g[:, 2] > g[:, 0]).any(1),
            "Negative gain at 50/65 dB": (g[:, 0:2] < 0).any((1, 2))}

# ---------------------------------------------------------------- per-ear errors and flags
def ear_mae(G):
    return np.abs(G - Y).mean(1)

EAR, FLAG, MOVE = {}, {}, {}
for m, G in FIXED.items():
    for r, f in REPAIRS.items():
        Gr = f(G)
        EAR[(m, r)] = ear_mae(Gr)
        FLAG[(m, r)] = {k: v.astype(float) for k, v in flags(Gr).items()}
        MOVE[(m, r)] = np.abs(Gr - G).mean(1)
for m in P:
    reps = ["none"] if m == "FAMGain-Net" else list(REPAIRS)
    for r in reps:
        Gs = {s: REPAIRS[r](P[m][s]) for s in avail}
        EAR[(m, r)] = np.mean([ear_mae(Gs[s]) for s in avail], axis=0)
        FLAG[(m, r)] = {k: np.mean([flags(Gs[s])[k] for s in avail], axis=0) for k in flags(Gs[avail[0]])}
        MOVE[(m, r)] = np.mean([np.abs(Gs[s] - P[m][s]).mean(1) for s in avail], axis=0)

# ---------------------------------------------------------------- patient-cluster bootstrap
pat, inv = np.unique(ids, return_inverse=True)
n_pat = len(pat)
BOOT = rng.integers(0, n_pat, size=(B, n_pat))
cnt = np.bincount(inv, minlength=n_pat)

def boot_mean(v):
    su = np.bincount(inv, weights=v, minlength=n_pat)
    return su[BOOT].sum(1) / cnt[BOOT].sum(1)

def ci(v, q=(2.5, 97.5)):
    lo, hi = np.percentile(boot_mean(v), q)
    return f"{lo:+.3f} to {hi:+.3f}"

def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"

def boot_p(v):
    dist = boot_mean(v); obs = v.mean()
    return 1.0 if obs == 0 else min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean()))

# ---------------------------------------------------------------- A. MAE before / after
MODELS = ["Ridge", "Gradient boosting", "MLP", "Wide&Deep", "FAMGain without monotone assembly"]
rowsA = []
for m in MODELS:
    base = EAR[(m, "none")]
    for r in ["ISO", "ISO+CLIP"]:
        diff = EAR[(m, r)] - base
        rowsA.append({"Model": m, "Repair": r, "MAE before, dB": round(base.mean(), 3),
                      "MAE after, dB": round(EAR[(m, r)].mean(), 3), "Change, dB": round(diff.mean(), 4),
                      "95% CI": ci(diff), "Bootstrap p": pfmt(boot_p(diff)),
                      "Ears where repair helped": f"{100*(diff < -1e-9).mean():.1f}%",
                      "Ears where repair hurt": f"{100*(diff > 1e-9).mean():.1f}%"})
rowsA.append({"Model": "FAMGain-Net (built-in assembly)", "Repair": "none",
              "MAE before, dB": round(EAR[("FAMGain-Net", "none")].mean(), 3),
              "MAE after, dB": round(EAR[("FAMGain-Net", "none")].mean(), 3), "Change, dB": 0.0,
              "95% CI": "", "Bootstrap p": "", "Ears where repair helped": "", "Ears where repair hurt": ""})
A = pd.DataFrame(rowsA)

# ---------------------------------------------------------------- B. plausibility after repair
rowsB = []
for (m, r), fl in FLAG.items():
    rowsB.append({"Model": m, "Repair": r, **{k: f"{100*v.mean():.1f}%" for k, v in fl.items()}})
Bt = pd.DataFrame(rowsB)

# ---------------------------------------------------------------- C. FAMGain-Net vs repaired models
rowsC = []
for m in MODELS:
    for r in ["ISO", "ISO+CLIP"]:
        diff = EAR[("FAMGain-Net", "none")] - EAR[(m, r)]
        lo90, hi90 = np.percentile(boot_mean(diff), [5, 95])
        rowsC.append({"Comparison": f"FAMGain-Net minus {m} + {r}",
                      "Difference, dB": round(diff.mean(), 3), "95% CI": ci(diff), "Bootstrap p": pfmt(boot_p(diff)),
                      "90% CI (TOST)": f"{lo90:+.3f} to {hi90:+.3f}",
                      f"Equivalent within +/-{MARGIN} dB": "Yes" if (lo90 > -MARGIN and hi90 < MARGIN) else "No"})
C = pd.DataFrame(rowsC)

# ---------------------------------------------------------------- D. how far the repair moved predictions
rowsD = []
for m in MODELS:
    for r in ["ISO", "ISO+CLIP"]:
        mv = MOVE[(m, r)]
        rowsD.append({"Model": m, "Repair": r, "Mean absolute change, dB": round(mv.mean(), 4),
                      "Ears changed at all": f"{100*(mv > 1e-9).mean():.1f}%",
                      "Largest change in an ear, dB": round(mv.max(), 3)})
D = pd.DataFrame(rowsD)

# ---------------------------------------------------------------- save and print
with pd.ExcelWriter(f"{OUT}/stage18_posthoc_correction.xlsx") as xw:
    A.to_excel(xw, sheet_name="A MAE before-after", index=False)
    Bt.to_excel(xw, sheet_name="B Plausibility", index=False)
    C.to_excel(xw, sheet_name="C FAMGain vs repaired", index=False)
    D.to_excel(xw, sheet_name="D Size of repair", index=False)
    pd.DataFrame({"Item": ["seeds", "bootstrap", "margin", "repairs"],
                  "Value": [str(avail), f"patient cluster, B={B}, seed {SEED}", f"+/-{MARGIN} dB",
                            "ISO = isotonic projection per ear and band; ISO+CLIP = ISO then max(gain, 0)"]}
                 ).to_excel(xw, sheet_name="Settings", index=False)

pd.set_option("display.width", 220, "display.max_columns", 20)
print("\nA. MAE before and after post-hoc repair"); print(A.to_string(index=False))
print("\nB. Plausibility (share of ears)"); print(Bt.to_string(index=False))
print("\nC. FAMGain-Net versus repaired models"); print(C.to_string(index=False))
print("\nD. Size of the repair"); print(D.to_string(index=False))
print(f"\nSaved {OUT}/stage18_posthoc_correction.xlsx")
