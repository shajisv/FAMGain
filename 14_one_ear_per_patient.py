# =============================================================================
# Stage 14 — SENSITIVITY: ONE EAR PER PATIENT
#
# 241 of the 465 patients contribute both ears, so in the ear-level MAE they
# weigh twice as much as unilateral patients, and their two ears are not
# independent. This stage checks whether the results depend on that.
# Nothing is re-trained: it re-scores the saved out-of-fold predictions.
#
#   (a) All ears (the main analysis, each ear weight 1)
#   (b) Patient-weighted: mean of each patient's ears, then mean over patients
#       (each patient weight 1), with a patient-cluster bootstrap 95% CI
#   (c) One ear drawn at random from each bilateral patient, R = 1000 draws:
#       mean over draws and the 2.5-97.5 percentile range of the draws
#       (this range shows the effect of WHICH ear is kept, not sampling error)
#   (d) Right ear only / left ear only for bilateral patients
#   (e) Plausibility (level-order violation) under one ear per patient
#
# Neural models: per-ear errors are averaged over the seed runs that exist
# (stage5{_seedN}, stage9{_seedN}); with only seed 42 present, that seed alone.
# =============================================================================
import os, sys, platform
import numpy as np
import pandas as pd

SEED = 42; rng = np.random.default_rng(SEED)
R, B = 1000, 2000
SEEDS = [42, 1, 2, 3, 4]
print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__, "|", platform.platform())
OUT = "stage14"; os.makedirs(OUT, exist_ok=True)

d = pd.read_csv("stage3/features.csv"); d = d[d.include_main].reset_index(drop=True)
AUD = [c for c in d.columns if c.startswith("aud_")]
NAL = [c for c in d.columns if c.startswith("nal_")]
Y = d[AUD].to_numpy(float); ids = d.ID.to_numpy(); right = d.right_ear.to_numpy().astype(bool)

def load(path, label):
    o = pd.read_csv(path)
    assert (o.ID.to_numpy() == ids).all(), f"ear order differs in {path}"
    return o[[f"{label}|{c}" for c in AUD]].to_numpy()

o4 = pd.read_csv("stage4/oof_predictions.csv"); assert (o4.ID.to_numpy() == ids).all()
PRED = {"NAL-NL2 default": [d[NAL].to_numpy(float)],
        "Ridge": [o4[[f"Ridge residual|{c}" for c in AUD]].to_numpy()],
        "Gradient boosting": [o4[[f"GBM residual|{c}" for c in AUD]].to_numpy()]}
NEURAL = {"MLP": ("stage5{}/oof_predictions_deep.csv", "MLP residual"),
          "Wide&Deep": ("stage5{}/oof_predictions_deep.csv", "Wide&Deep residual"),
          "FAMGain-Net": ("stage9{}/oof_predictions_famgain.csv", "FAMGain-Net")}
avail = [s for s in SEEDS if os.path.exists("stage9{}/oof_predictions_famgain.csv".format("" if s == 42 else f"_seed{s}"))
         and os.path.exists("stage5{}/oof_predictions_deep.csv".format("" if s == 42 else f"_seed{s}"))]
print(f"seed runs used for neural models: {avail}")
for m, (t, lab) in NEURAL.items():
    PRED[m] = [load(t.format("" if s == 42 else f"_seed{s}"), lab) for s in avail]
MODELS = list(PRED)

EAR = {m: np.mean([np.abs(G - Y).mean(1) for G in PRED[m]], 0) for m in MODELS}           # per-ear MAE
def level_order(G):
    g = np.rint(G).reshape(-1, 3, 6); return ((g[:, 0] < g[:, 1]) | (g[:, 1] < g[:, 2])).any(1)
LO = {m: np.mean([level_order(G) for G in PRED[m]], 0) for m in MODELS}                  # per-ear share of runs violating

pat, inv = np.unique(ids, return_inverse=True); n_pat = len(pat); cnt = np.bincount(inv, minlength=n_pat)
bilateral = cnt[inv] == 2
print(f"patients {n_pat}: bilateral {int((cnt == 2).sum())}, unilateral {int((cnt == 1).sum())}; ears {len(d)}")

def pmean(v): return np.bincount(inv, weights=v, minlength=n_pat) / cnt                    # per-patient mean

# ---- ear index lists for the one-ear variants
uni_idx = np.where(~bilateral)[0]
pairs = {}
for i in np.where(bilateral)[0]: pairs.setdefault(ids[i], []).append(i)
pairs = np.array([v for v in pairs.values()])                                            # (241, 2)
right_first = np.where(right[pairs[:, 0]][:, None], pairs, pairs[:, ::-1])                # column 0 = right ear
idx_right = np.concatenate([uni_idx, right_first[:, 0]])
idx_left = np.concatenate([uni_idx, right_first[:, 1]])
draws = [np.concatenate([uni_idx, pairs[np.arange(len(pairs)), rng.integers(0, 2, len(pairs))]]) for _ in range(R)]

# ---------------------------------------------------------------- table 1: MAE per model
rows = []
for m in MODELS:
    rd = np.array([EAR[m][ix].mean() for ix in draws])
    rows.append({"Model": m, "(a) All ears, n = %d" % len(d): round(EAR[m].mean(), 3),
                 "(b) Patient-weighted, n = %d" % n_pat: round(pmean(EAR[m]).mean(), 3),
                 "(c) One random ear, mean of %d draws" % R: round(rd.mean(), 3),
                 "(c) range over draws (2.5-97.5%)": f"{np.percentile(rd, 2.5):.3f}-{np.percentile(rd, 97.5):.3f}",
                 "(d) Right ear if bilateral": round(EAR[m][idx_right].mean(), 3),
                 "(d) Left ear if bilateral": round(EAR[m][idx_left].mean(), 3)})
T1 = pd.DataFrame(rows)

# ---------------------------------------------------------------- table 2: paired differences
BOOT = rng.integers(0, n_pat, size=(B, n_pat))
COMP = [("FAMGain-Net", "NAL-NL2 default"), ("Ridge", "NAL-NL2 default"), ("FAMGain-Net", "Ridge"),
        ("MLP", "Ridge"), ("FAMGain-Net", "MLP"), ("FAMGain-Net", "Wide&Deep")]
rows = []
for a, b in COMP:
    diff = EAR[a] - EAR[b]
    pd_ = pmean(diff); bd = pd_[BOOT].mean(1); lo, hi = np.percentile(bd, [2.5, 97.5])
    su = np.bincount(inv, weights=diff, minlength=n_pat); be = su[BOOT].sum(1) / cnt[BOOT].sum(1)
    lo_e, hi_e = np.percentile(be, [2.5, 97.5])
    rd = np.array([diff[ix].mean() for ix in draws])
    rows.append({"Comparison": f"{a} minus {b}",
                 "(a) All ears, dB (95% CI)": f"{diff.mean():+.3f} ({lo_e:+.3f} to {hi_e:+.3f})",
                 "(b) Patient-weighted, dB (95% CI)": f"{pd_.mean():+.3f} ({lo:+.3f} to {hi:+.3f})",
                 "(c) One random ear: mean of draws, dB": round(rd.mean(), 3),
                 "(c) range over draws, dB": f"{np.percentile(rd, 2.5):+.3f} to {np.percentile(rd, 97.5):+.3f}",
                 "(c) draws where first model is better": f"{100*(rd < 0).mean():.1f}%",
                 "Same sign in (a), (b) and all draws": "Yes" if (np.sign(diff.mean()) == np.sign(pd_.mean()) and
                                                             (np.all(rd < 0) or np.all(rd > 0)) and
                                                             np.sign(rd[0]) == np.sign(diff.mean())) else "No"})
T2 = pd.DataFrame(rows)

# ---------------------------------------------------------------- table 3: plausibility
rows = []
for m in MODELS:
    rd = np.array([LO[m][ix].mean() for ix in draws])
    rows.append({"Model": m, "Level-order violation, all ears %": round(100 * LO[m].mean(), 1),
                 "Patient-weighted %": round(100 * pmean(LO[m]).mean(), 1),
                 "One random ear, mean of draws %": round(100 * rd.mean(), 1),
                 "Range over draws %": f"{100*np.percentile(rd, 2.5):.1f}-{100*np.percentile(rd, 97.5):.1f}"})
T3 = pd.DataFrame(rows)

# ---------------------------------------------------------------- table 4: bilateral vs unilateral patients
rows = []
for m in MODELS:
    rows.append({"Model": m, "Unilateral patients (ears = %d)" % len(uni_idx): round(EAR[m][~bilateral].mean(), 3),
                 "Bilateral patients (ears = %d)" % int(bilateral.sum()): round(EAR[m][bilateral].mean(), 3)})
T4 = pd.DataFrame(rows)
# agreement between a bilateral patient's two ears (does one ear tell us about the other?)
r_err = {m: np.corrcoef(EAR[m][pairs[:, 0]], EAR[m][pairs[:, 1]])[0, 1] for m in MODELS}
T4["Correlation of error between the two ears (bilateral)"] = [round(r_err[m], 2) for m in MODELS]

notes = pd.DataFrame({"Note": [
    f"Neural models use seed runs {avail}; per-ear errors are averaged over them.",
    "(b) gives each patient weight 1 whatever the number of ears; its CI is a patient-cluster bootstrap (B = %d)." % B,
    "(c) keeps every unilateral ear and one random ear of each bilateral patient (465 ears); its range is over %d draws." % R,
    "The (c) range shows how much the choice of ear matters; it is not a confidence interval.",
    "Correlation of error between the two ears: high values mean the two ears carry overlapping information, "
    "which is why all inference uses the patient as the unit."]})
with pd.ExcelWriter(f"{OUT}/stage14_one_ear_per_patient.xlsx") as xw:
    T1.to_excel(xw, sheet_name="MAE per model", index=False)
    T2.to_excel(xw, sheet_name="Paired differences", index=False)
    T3.to_excel(xw, sheet_name="Level-order violation", index=False)
    T4.to_excel(xw, sheet_name="Bilateral vs unilateral", index=False)
    notes.to_excel(xw, sheet_name="Notes", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
for t in (T1, T2, T3, T4): print(t.to_string(index=False)); print()
print(f"Saved {OUT}/stage14_one_ear_per_patient.xlsx")
