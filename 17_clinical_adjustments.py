# =============================================================================
# Stage 17 — PAPER 2: HOW AUDIOLOGISTS MODIFY THE NAL-NL2 STARTING GAINS
# (clinical analysis, no machine learning; main cohort 706 ears / 465 patients)
#
# Adjustment = audiologist-set gain minus NAL-NL2 default (acclimatization-
# reduced starting) gain, dB, for 3 input levels x 6 bands.
#   A. Size and shape: mean, SD, % raised / unchanged / lowered per band x level
#   B. Level dependence: change of the 50-80 dB gain difference, compression
#      ratio CR = 30 / (30 + G80 - G50) per band, audiologist vs NAL-NL2
#   C. Who receives larger adjustments: linear mixed model of the ear's mean
#      adjustment (18 targets) with a random intercept per patient
#   D. Agreement between the two ears of bilateral patients
#   E. Plausibility of audiologist settings
# CIs: patient-cluster bootstrap (B = 2000, seed 42) unless model-based.
# Output: stage17/stage17_clinical_adjustments.xlsx
# =============================================================================
import os, sys, platform
import numpy as np
import pandas as pd
import scipy
from scipy.stats import spearmanr
import statsmodels
import statsmodels.formula.api as smf

SEED = 42; rng = np.random.default_rng(SEED); B = 2000
print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scipy", scipy.__version__, "| statsmodels", statsmodels.__version__, "|", platform.platform())
OUT = "stage17"; os.makedirs(OUT, exist_ok=True)

df = pd.read_csv("audit_clean_dedup.csv")
d = df[df.include_main].reset_index(drop=True)
LEVELS, BANDS = ["50", "65", "80"], ["310", "850", "1.5K", "2.5K", "3.6K", "6.7K"]
AUD = [f"Gain{l}_{b}" for l in LEVELS for b in BANDS]
A = d[AUD].to_numpy(float); N = d[[c + "D" for c in AUD]].to_numpy(float); ADJ = A - N
ids = d.ID.to_numpy(); pat, inv = np.unique(ids, return_inverse=True); cnt = np.bincount(inv)
BOOT = rng.integers(0, len(pat), size=(B, len(pat)))
print(f"ears {len(d)}, patients {len(pat)}")

def ci(v):
    su = np.bincount(inv, weights=v, minlength=len(pat)); m = su[BOOT].sum(1) / cnt[BOOT].sum(1)
    return np.percentile(m, [2.5, 97.5])

# ---------------------------------------------------------------- A. size and shape
rows = []
for j, c in enumerate(AUD):
    l, b = c[4:6], c[7:]; x = ADJ[:, j]; lo, hi = ci(x)
    rows.append({"Input level, dB SPL": int(l), "Band, Hz": b, "NAL-NL2 mean, dB": round(N[:, j].mean(), 1),
                 "Audiologist mean, dB": round(A[:, j].mean(), 1), "Adjustment mean, dB": round(x.mean(), 2),
                 "95% CI": f"{lo:.2f} to {hi:.2f}", "SD, dB": round(x.std(ddof=1), 2),
                 "Raised, %": round(100 * (x > 0).mean(), 1), "Unchanged, %": round(100 * (x == 0).mean(), 1),
                 "Lowered, %": round(100 * (x < 0).mean(), 1), "Median [IQR]": f"{np.median(x):.0f} [{np.percentile(x,25):.0f} to {np.percentile(x,75):.0f}]"})
TA = pd.DataFrame(rows)
ear_mean = ADJ.mean(1); ear_abs = np.abs(ADJ).mean(1)
lo, hi = ci(ear_mean)
overall = pd.DataFrame({"Measure": [
    "Ear mean adjustment, dB (95% CI)", "Ears with mean adjustment > 0", "Ears with every target unchanged",
    "Ears near default (mean |adjustment| <= 3 dB)", "Ears with any adjustment > 10 dB", "Ears with any adjustment > 20 dB",
    "Ears with any band lowered by > 5 dB"],
    "Value": [f"{ear_mean.mean():.2f} ({lo:.2f} to {hi:.2f})", f"{(ear_mean > 0).sum()} ({100*(ear_mean > 0).mean():.1f}%)",
              f"{(np.abs(ADJ).max(1) == 0).sum()}", f"{(ear_abs <= 3).sum()} ({100*(ear_abs <= 3).mean():.1f}%)",
              f"{(np.abs(ADJ).max(1) > 10).sum()} ({100*(np.abs(ADJ).max(1) > 10).mean():.1f}%)",
              f"{(np.abs(ADJ).max(1) > 20).sum()} ({100*(np.abs(ADJ).max(1) > 20).mean():.1f}%)",
              f"{(ADJ.min(1) < -5).sum()} ({100*(ADJ.min(1) < -5).mean():.1f}%)"]})

# ---------------------------------------------------------------- B. level dependence and compression
rows = []
for k, b in enumerate(BANDS):
    a50, a65, a80 = ADJ[:, k], ADJ[:, 6 + k], ADJ[:, 12 + k]
    sp_aud = A[:, k] - A[:, 12 + k]; sp_nal = N[:, k] - N[:, 12 + k]
    diff = sp_aud - sp_nal; lo, hi = ci(diff)
    cr = lambda s: 30.0 / (30.0 - s)          # G80 - G50 = -spread
    rows.append({"Band, Hz": b, "Adjustment at 50 dB": round(a50.mean(), 2), "at 65 dB": round(a65.mean(), 2),
                 "at 80 dB": round(a80.mean(), 2),
                 "G50-G80 spread, NAL-NL2, dB": round(sp_nal.mean(), 2), "G50-G80 spread, audiologist, dB": round(sp_aud.mean(), 2),
                 "Change in spread, dB (95% CI)": f"{diff.mean():+.2f} ({lo:+.2f} to {hi:+.2f})",
                 "Median CR, NAL-NL2": round(np.median(cr(sp_nal)), 2), "Median CR, audiologist": round(np.median(cr(sp_aud)), 2),
                 "Spread increased / unchanged / decreased, %": f"{100*(diff>0).mean():.0f} / {100*(diff==0).mean():.0f} / {100*(diff<0).mean():.0f}"})
TB = pd.DataFrame(rows)

# ---------------------------------------------------------------- C. who receives larger adjustments
FR = ["250", "500", "1K", "2K", "4K", "8K"]
ac = d[[f"AudioGram {f}" for f in FR]].to_numpy(float)
m = pd.DataFrame({"y": ear_mean, "ID": ids,
                  "pta10": (ac[:, 1:4].mean(1) - 60) / 10,                          # per 10 dB, centred at 60 dB HL
                  "slope10": (ac[:, 3:6].mean(1) - ac[:, 0:3].mean(1)) / 10,
                  "loss": d.loss_type_clinical.replace({"Conductive": "Mixed/Conductive", "Mixed": "Mixed/Conductive"}),
                  "device": d.device_family.map({"RIC": "RIC", "BTE power (UP)": "BTE power", "Other (CIC/ITE/other)": "Other"}),
                  "age10": (d.Age - 65) / 10, "female": (d.Sex == "Female").astype(int),
                  "prior": d["Previous Fitting"].map({"Yes": 1, "No": 0}),
                  "bilateral": d.groupby("ID")["Ear Type"].transform("nunique").eq(2).astype(int).to_numpy(),
                  "right": (d["Ear Type"] == "Right").astype(int),
                  "software": d["scout version"].str.extract(r"(5\.\d+)")[0]})
m = m.dropna().reset_index(drop=True)
form = ("y ~ pta10 + slope10 + C(loss, Treatment('Sensorineural')) + C(device, Treatment('RIC')) + age10 + female"
        " + prior + bilateral + right + C(software, Treatment('5.7'))")
fit = smf.mixedlm(form, m, groups=m["ID"]).fit(reml=True)
co = fit.params; se = fit.bse; pv = fit.pvalues; cil = fit.conf_int()
names = {"Intercept": "Intercept (RIC, SNHL, PTA 60 dB HL, age 65, male, new user, unilateral, left, Scout 5.7)",
         "pta10": "PTA 0.5/1/2 kHz, per 10 dB", "slope10": "HF minus LF threshold, per 10 dB",
         "C(loss, Treatment('Sensorineural'))[T.Mixed/Conductive]": "Mixed or conductive (vs sensorineural)",
         "C(loss, Treatment('Sensorineural'))[T.BC not available]": "BC not available (vs sensorineural)",
         "C(device, Treatment('RIC'))[T.BTE power]": "BTE power device (vs RIC)",
         "C(device, Treatment('RIC'))[T.Other]": "Other style (vs RIC)", "age10": "Age, per 10 years",
         "female": "Female", "prior": "Prior hearing-aid use", "bilateral": "Bilateral fitting", "right": "Right ear",
         "C(software, Treatment('5.7'))[T.5.4]": "Scout 5.4 (vs 5.7)", "C(software, Treatment('5.7'))[T.5.10]": "Scout 5.10 (vs 5.7)"}
TC = pd.DataFrame([{"Term": names.get(k, k), "Estimate, dB": round(co[k], 2),
                    "95% CI": f"{cil.loc[k, 0]:.2f} to {cil.loc[k, 1]:.2f}", "p": "<0.001" if pv[k] < 0.001 else f"{pv[k]:.3f}"}
                   for k in co.index if k != "Group Var"])
var_pat = float(fit.cov_re.iloc[0, 0]); var_res = float(fit.scale)
TC_note = pd.DataFrame({"Item": ["Ears / patients in model", "Patient variance (dB^2)", "Residual variance (dB^2)",
                                  "Intraclass correlation (two ears of a patient)"],
                        "Value": [f"{len(m)} / {m.ID.nunique()}", round(var_pat, 2), round(var_res, 2),
                                  round(var_pat / (var_pat + var_res), 2)]})

# ---------------------------------------------------------------- D. two ears
bil = d.groupby("ID").filter(lambda g: g["Ear Type"].nunique() == 2)
piv = bil.pivot_table(index="ID", columns="Ear Type", values="mean_adjust_dB")
rho = spearmanr(piv.Right, piv.Left)
TD = pd.DataFrame({"Measure": ["Bilateral patients", "Spearman rho, right vs left mean adjustment",
                               "Median |right - left|, dB", "Pairs within 3 dB"],
                   "Value": [len(piv), round(rho.statistic, 2), round(np.median(np.abs(piv.Right - piv.Left)), 2),
                             f"{100*(np.abs(piv.Right - piv.Left) <= 3).mean():.1f}%"]})

# ---------------------------------------------------------------- E. plausibility of audiologist settings
def plaus(G):
    g = np.rint(G).reshape(-1, 3, 6)
    return {"Gain rises with input level (any band)": ((g[:, 0] < g[:, 1]) | (g[:, 1] < g[:, 2])).any(1),
            "Expansion, G80 > G50 (any band)": (g[:, 2] > g[:, 0]).any(1),
            "Negative gain at 50/65 dB SPL": (g[:, 0:2] < 0).any((1, 2)),
            "Adjacent-band step > 19 dB": (np.abs(np.diff(g, axis=2)) > 19).any((1, 2))}
pa, pn = plaus(A), plaus(N)
TE = pd.DataFrame([{"Check": k, "Audiologist, ears (%)": f"{pa[k].sum()} ({100*pa[k].mean():.1f}%)",
                    "NAL-NL2 default, ears (%)": f"{pn[k].sum()} ({100*pn[k].mean():.1f}%)"} for k in pa])

# ---------------------------------------------------------------- subgroup means (patient-cluster CI)
rows = []
grp = {"Clark grade": d.clark_grade, "Device": d.device_family, "Loss type": d.loss_type_clinical,
       "Prior hearing-aid use": d["Previous Fitting"], "Sex": d.Sex}
grp["Fitting"] = np.where(d.groupby("ID")["Ear Type"].transform("nunique").eq(2), "Bilateral", "Unilateral")
grp["Age group"] = pd.cut(d.Age, [17, 44, 59, 74, 120], labels=["18-44", "45-59", "60-74", "75+"]).astype(str)
order = {"Clark grade": ["Mild", "Moderate", "Moderately severe", "Severe", "Profound"]}
for f, s in grp.items():
    s = pd.Series(s, index=d.index).astype(object).fillna("nan").astype(str)
    for lev in order.get(f, sorted(s.unique())):
        if lev in ("nan", ""): continue
        k = (s == lev).to_numpy(); v = ear_mean[k]
        p_, i_ = np.unique(ids[k], return_inverse=True); c_ = np.bincount(i_)
        bt = rng.integers(0, len(p_), size=(B, len(p_))); su = np.bincount(i_, weights=v)
        lo, hi = np.percentile(su[bt].sum(1) / c_[bt].sum(1), [2.5, 97.5])
        rows.append({"Factor": f, "Level": lev, "Ears": int(k.sum()), "Mean adjustment, dB": round(v.mean(), 2),
                     "95% CI": f"{lo:.2f} to {hi:.2f}", "Mean at 1.5-3.6 kHz, 65 dB": round(ADJ[k][:, 8:11].mean(), 2),
                     "Mean at 310 Hz, 65 dB": round(ADJ[k][:, 6].mean(), 2)})
TS = pd.DataFrame(rows)

with pd.ExcelWriter(f"{OUT}/stage17_clinical_adjustments.xlsx") as xw:
    overall.to_excel(xw, sheet_name="Overall", index=False)
    TA.to_excel(xw, sheet_name="A By band and level", index=False)
    TB.to_excel(xw, sheet_name="B Level dependence", index=False)
    TS.to_excel(xw, sheet_name="Subgroups", index=False)
    TC.to_excel(xw, sheet_name="C Mixed model", index=False); TC_note.to_excel(xw, sheet_name="C Model info", index=False)
    TD.to_excel(xw, sheet_name="D Two ears", index=False)
    TE.to_excel(xw, sheet_name="E Plausibility", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
for t in (overall, TA, TB, TS, TC, TC_note, TD, TE): print(t.to_string(index=False)); print()
print(f"Saved {OUT}/stage17_clinical_adjustments.xlsx")

# ---------------------------------------------------------------- figures for paper 2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "xtick.color": "#555555", "ytick.color": "#555555",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
COL = {"50": "#257de0", "65": "#191919", "80": "#9a9a9a"}
fig, ax = plt.subplots(figsize=(7.0, 3.8)); x = np.arange(6)
for li, l in enumerate(LEVELS):
    mu = [ADJ[:, li * 6 + k].mean() for k in range(6)]; cis = np.array([ci(ADJ[:, li * 6 + k]) for k in range(6)])
    off = (li - 1) * 0.08
    ax.errorbar(x + off, mu, yerr=[np.array(mu) - cis[:, 0], cis[:, 1] - np.array(mu)], color=COL[l], marker="o", ms=5,
                lw=1.8, capsize=2, label=f"{l} dB SPL input")
ax.axhline(0, color="#bbbbbb", lw=0.8)
ax.set_xticks(x, ["310", "850", "1500", "2500", "3600", "6700"]); ax.set_xlabel("Band centre frequency, Hz")
ax.set_ylabel("Adjustment from starting gain, dB"); ax.set_ylim(-1, 11)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.savefig(f"{OUT}/fig1_adjustment_by_band_level.png"); plt.close(fig)

GR = ["Mild", "Moderate", "Moderately severe", "Severe", "Profound"]
fig, ax = plt.subplots(figsize=(7.0, 3.8))
for dv, c, off in (("RIC", "#257de0", -0.1), ("BTE power (UP)", "#191919", 0.1)):
    mus, los, his, xs, ns = [], [], [], [], []
    for gi, g in enumerate(GR):
        k = ((d.clark_grade == g) & (d.device_family == dv)).to_numpy()
        if k.sum() < 10: continue
        v = ear_mean[k]; p_, i_ = np.unique(ids[k], return_inverse=True); c_ = np.bincount(i_)
        bt = rng.integers(0, len(p_), size=(B, len(p_))); su = np.bincount(i_, weights=v)
        lo_, hi_ = np.percentile(su[bt].sum(1) / c_[bt].sum(1), [2.5, 97.5])
        mus.append(v.mean()); los.append(lo_); his.append(hi_); xs.append(gi + off); ns.append(int(k.sum()))
    mus = np.array(mus)
    ax.errorbar(xs, mus, yerr=[mus - np.array(los), np.array(his) - mus], color=c, marker="o", ms=5, lw=1.8, capsize=2,
                label="Power BTE" if dv.startswith("BTE") else "RIC")
    for xx, yy, nn in zip(xs, his, ns): ax.text(xx, yy + 0.4, f"n={nn}", ha="center", fontsize=7.5, color="#666666")
ax.axhline(0, color="#bbbbbb", lw=0.8)
ax.set_xticks(range(5), ["Mild", "Moderate", "Moderately\nsevere", "Severe", "Profound"]); ax.set_xlabel("Clark grade")
ax.set_ylabel("Ear mean adjustment, dB"); ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.savefig(f"{OUT}/fig2_adjustment_by_grade_device.png"); plt.close(fig)
print("Saved figures fig1, fig2")
