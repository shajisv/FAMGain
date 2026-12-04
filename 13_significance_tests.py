# =============================================================================
# Stage 13 — STATISTICAL SIGNIFICANCE AND EQUIVALENCE
#
# Uses the out-of-fold predictions that stages 4, 5 and 9 already save:
#   stage4/oof_predictions.csv                      NAL-NL2, ridge, GBM (deterministic)
#   stage5{_seedN}/oof_predictions_deep.csv         MLP, Wide&Deep      (5 seeds)
#   stage9{_seedN}/oof_predictions_famgain.csv      FAMGain-Net + ablations (5 seeds)
# Nothing is re-trained. Run after run_all.py, the seed loop and stage 11.
#
# Unit of analysis = PATIENT (both ears of a patient are correlated), so every
# confidence interval comes from a patient-cluster bootstrap (B = 2000).
# Neural models: per-ear errors are averaged over the 5 seed runs first, so the
# interval reflects patient sampling of the seed-averaged difference; the
# spread over seeds is reported in stage 11.
#
# A. MAE differences between models: mean, 95% CI, bootstrap p-value,
#    Holm-adjusted p-values over the family, and a patient-level Wilcoxon
#    signed-rank test (each patient's mean error over ears and targets).
# B. Equivalence (TOST) of FAMGain-Net vs MLP and vs Wide&Deep: equivalent if
#    the 90% CI lies inside +/- MARGIN dB. MARGIN = 0.25 dB is a PROPOSAL and
#    must be agreed with the supervisor before the analysis is reported
#    (pre-specify it; do not tune it after seeing the result). The table also
#    gives the smallest margin that would be met.
# C. Plausibility (level-order, expansion, negative gain): difference in the
#    share of ears, cluster-bootstrap 95% CI, plus an exact McNemar test per
#    seed (McNemar assumes independent ears, so it is secondary).
# D. MAE difference by Clark grade (FAMGain-Net vs NAL-NL2 and vs MLP).
# =============================================================================
import os, sys, platform
import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon, binomtest

SEED = 42
rng = np.random.default_rng(SEED)
B = 2000
MARGIN = 0.25            # dB, equivalence margin: AGREE WITH SUPERVISOR FIRST
SEEDS = [42, 1, 2, 3, 4]
print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scipy", scipy.__version__, "|", platform.platform())
OUT = "stage13"; os.makedirs(OUT, exist_ok=True)

d = pd.read_csv("stage3/features.csv"); d = d[d.include_main].reset_index(drop=True)
AUD = [c for c in d.columns if c.startswith("aud_")]
NAL = [c for c in d.columns if c.startswith("nal_")]
Y = d[AUD].to_numpy(float); ids = d.ID.to_numpy(); clark = d.clark_grade.astype(str).to_numpy()
print(f"ears {len(d)}, patients {d.ID.nunique()}")

def load(path, label):
    o = pd.read_csv(path)
    assert (o.ID.to_numpy() == ids).all(), f"ear order differs in {path}"
    return o[[f"{label}|{c}" for c in AUD]].to_numpy()

o4 = pd.read_csv("stage4/oof_predictions.csv"); assert (o4.ID.to_numpy() == ids).all()
FIXED = {"NAL-NL2 default": d[NAL].to_numpy(float),
         "Ridge": o4[[f"Ridge residual|{c}" for c in AUD]].to_numpy(),
         "Gradient boosting": o4[[f"GBM residual|{c}" for c in AUD]].to_numpy()}
NEURAL = {"MLP": ("stage5{}/oof_predictions_deep.csv", "MLP residual"),
          "Wide&Deep": ("stage5{}/oof_predictions_deep.csv", "Wide&Deep residual"),
          "FAMGain-Net": ("stage9{}/oof_predictions_famgain.csv", "FAMGain-Net"),
          "FAMGain without monotone assembly": ("stage9{}/oof_predictions_famgain.csv", "FAMGain without monotone assembly"),
          "FAMGain without frequency alignment": ("stage9{}/oof_predictions_famgain.csv", "FAMGain without frequency alignment")}
avail = [s for s in SEEDS if os.path.exists(("stage9{}/oof_predictions_famgain.csv").format("" if s == 42 else f"_seed{s}"))]
if len(avail) < len(SEEDS):
    print(f"WARNING: only seeds {avail} found; run the seed loop for all 5 seeds before reporting.")
P = {m: {s: load(t.format("" if s == 42 else f"_seed{s}"), lab) for s in avail} for m, (t, lab) in NEURAL.items()}

# per-ear MAE (over 18 targets); neural = mean over seeds
EAR = {m: np.abs(G - Y).mean(1) for m, G in FIXED.items()}
for m in P:
    EAR[m] = np.mean([np.abs(P[m][s] - Y).mean(1) for s in avail], axis=0)

# patient-cluster bootstrap machinery (same resamples for every comparison)
pat, inv = np.unique(ids, return_inverse=True)
n_pat = len(pat)
BOOT = rng.integers(0, n_pat, size=(B, n_pat))
cnt = np.bincount(inv, minlength=n_pat)

def boot_mean(v):
    """Cluster-bootstrap distribution of the ear-level mean of v."""
    su = np.bincount(inv, weights=v, minlength=n_pat)
    return su[BOOT].sum(1) / cnt[BOOT].sum(1)

def boot_p(dist, obs):
    """Two-sided bootstrap p-value for H0: difference = 0 (percentile method)."""
    return min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean())) if obs != 0 else 1.0

def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); m = len(p); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj

def patient_mean(v):
    return np.bincount(inv, weights=v, minlength=n_pat) / cnt

# ---------------------------------------------------------------- A. MAE differences
PAIRS = [("FAMGain-Net", "NAL-NL2 default"), ("Ridge", "NAL-NL2 default"), ("MLP", "NAL-NL2 default"),
         ("FAMGain-Net", "Ridge"), ("MLP", "Ridge"), ("FAMGain-Net", "MLP"), ("FAMGain-Net", "Wide&Deep"),
         ("FAMGain-Net", "Gradient boosting"),
         ("FAMGain-Net", "FAMGain without frequency alignment"), ("FAMGain-Net", "FAMGain without monotone assembly")]
rows = []
for a, b in PAIRS:
    diff = EAR[a] - EAR[b]; dist = boot_mean(diff); obs = diff.mean()
    lo, hi = np.percentile(dist, [2.5, 97.5])
    w = wilcoxon(patient_mean(EAR[a]), patient_mean(EAR[b]), zero_method="wilcox")
    rows.append({"Comparison": f"{a} minus {b}", "MAE first, dB": round(EAR[a].mean(), 3), "MAE second, dB": round(EAR[b].mean(), 3),
                 "Difference, dB": round(obs, 3), "95% CI": f"{lo:+.3f} to {hi:+.3f}",
                 "Bootstrap p": boot_p(dist, obs), "Wilcoxon p (patients)": w.pvalue,
                 "Patients where first is better": f"{100*(patient_mean(EAR[a]) < patient_mean(EAR[b])).mean():.1f}%"})
A = pd.DataFrame(rows)
A["Holm-adjusted p (bootstrap)"] = holm(A["Bootstrap p"].to_numpy())
A["Holm-adjusted p (Wilcoxon)"] = holm(A["Wilcoxon p (patients)"].to_numpy())
for c in ["Bootstrap p", "Wilcoxon p (patients)", "Holm-adjusted p (bootstrap)", "Holm-adjusted p (Wilcoxon)"]:
    A[c] = A[c].map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")

# ---------------------------------------------------------------- B. equivalence (TOST)
eq = []
for a, b in [("FAMGain-Net", "MLP"), ("FAMGain-Net", "Wide&Deep"), ("MLP", "Wide&Deep"), ("FAMGain-Net", "Ridge")]:
    diff = EAR[a] - EAR[b]; dist = boot_mean(diff); obs = diff.mean()
    lo90, hi90 = np.percentile(dist, [5, 95])
    p_low, p_up = (dist <= -MARGIN).mean(), (dist >= MARGIN).mean()
    eq.append({"Comparison": f"{a} minus {b}", "Difference, dB": round(obs, 3), "90% CI": f"{lo90:+.3f} to {hi90:+.3f}",
               "Margin, dB": f"+/-{MARGIN}", "TOST p (max of two one-sided)": max(p_low, p_up),
               f"Equivalent within +/-{MARGIN} dB": "Yes" if (lo90 > -MARGIN and hi90 < MARGIN) else "No",
               "Smallest margin met, dB": round(max(abs(lo90), abs(hi90)), 3)})
Bq = pd.DataFrame(eq)
Bq["TOST p (max of two one-sided)"] = Bq["TOST p (max of two one-sided)"].map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")

# ---------------------------------------------------------------- C. plausibility
def flags(G):
    g = np.rint(G).reshape(-1, 3, 6)
    return {"Level-order violation": ((g[:, 0] < g[:, 1]) | (g[:, 1] < g[:, 2])).any(1),
            "Expansion (CR < 1)": (g[:, 2] > g[:, 0]).any(1),            # 30/(30+G80-G50) < 1  <=>  G80 > G50
            "Negative gain at 50/65 dB": (g[:, 0:2] < 0).any((1, 2))}
FL = {m: flags(G) for m, G in FIXED.items()}
FLs = {m: {s: flags(P[m][s]) for s in avail} for m in P}
def share(m, k):  # per-ear share of seed runs that violate (0/1 for deterministic models)
    return FL[m][k].astype(float) if m in FL else np.mean([FLs[m][s][k] for s in avail], axis=0)
pl = []
for a, b in [("FAMGain-Net", "MLP"), ("FAMGain-Net", "Ridge"), ("FAMGain-Net", "Wide&Deep"),
             ("FAMGain-Net", "Gradient boosting"), ("FAMGain-Net", "FAMGain without monotone assembly")]:
    for k in ["Level-order violation", "Expansion (CR < 1)", "Negative gain at 50/65 dB"]:
        diff = share(a, k) - share(b, k); dist = boot_mean(diff); lo, hi = np.percentile(dist, [2.5, 97.5])
        # exact McNemar per seed (discordant ears); seed list for neural, single run otherwise
        mc = []
        for s in avail:
            fa = FL[a][k] if a in FL else FLs[a][s][k]; fb = FL[b][k] if b in FL else FLs[b][s][k]
            n01, n10 = int((fa & ~fb).sum()), int((~fa & fb).sum())
            mc.append(binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0)
        pl.append({"Comparison": f"{a} minus {b}", "Check": k, "First, % ears": round(100 * share(a, k).mean(), 1),
                   "Second, % ears": round(100 * share(b, k).mean(), 1),
                   "Difference, percentage points": round(100 * diff.mean(), 1),
                   "95% CI (cluster bootstrap)": f"{100*lo:+.1f} to {100*hi:+.1f}",
                   "Exact McNemar p, largest over seeds": "<0.001" if max(mc) < 0.001 else f"{max(mc):.3f}"})
C = pd.DataFrame(pl)

# ---------------------------------------------------------------- D. by Clark grade
GR = ["Mild", "Moderate", "Moderately severe", "Severe", "Profound"]
gr = []
for g in GR:
    m = clark == g; sub_ids = ids[m]
    p_g, inv_g = np.unique(sub_ids, return_inverse=True); c_g = np.bincount(inv_g)
    bt = rng.integers(0, len(p_g), size=(B, len(p_g)))
    r = {"Clark grade": g, "Ears": int(m.sum()), "Patients": len(p_g)}
    for a, b in [("FAMGain-Net", "NAL-NL2 default"), ("FAMGain-Net", "MLP")]:
        diff = (EAR[a] - EAR[b])[m]; su = np.bincount(inv_g, weights=diff)
        dist = su[bt].sum(1) / c_g[bt].sum(1); lo, hi = np.percentile(dist, [2.5, 97.5])
        r[f"{a} minus {b}, dB (95% CI)"] = f"{diff.mean():+.2f} ({lo:+.2f} to {hi:+.2f})"
    gr.append(r)
D = pd.DataFrame(gr)

notes = pd.DataFrame({"Note": [
    f"Seeds used: {avail}. Neural per-ear errors averaged over these seed runs before testing.",
    f"Patient-cluster bootstrap, B = {B}, seed {SEED}; the same resamples are used for every comparison in A, B and C.",
    "Bootstrap p: two-sided percentile p-value for a zero difference. Holm adjustment over the 10 comparisons in table A.",
    "Wilcoxon: signed-rank test on patient-level mean errors (465 paired patients), independent of the bootstrap.",
    f"Equivalence margin +/-{MARGIN} dB is a proposal; it must be fixed with the supervisor before reporting.",
    "McNemar treats ears as independent (both ears of a patient are not), so the cluster-bootstrap CI is the primary result in C.",
    "Expansion check uses G80 > G50 in any band, which is the same as compression ratio 30/(30 + G80 - G50) < 1."]})

with pd.ExcelWriter(f"{OUT}/stage13_significance.xlsx") as xw:
    A.to_excel(xw, sheet_name="A MAE differences", index=False)
    Bq.to_excel(xw, sheet_name="B Equivalence TOST", index=False)
    C.to_excel(xw, sheet_name="C Plausibility", index=False)
    D.to_excel(xw, sheet_name="D By Clark grade", index=False)
    notes.to_excel(xw, sheet_name="Notes", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_colwidth", 60)
for t in (A, Bq, C, D): print(t.to_string(index=False)); print()
print(f"Saved {OUT}/stage13_significance.xlsx")
