# =============================================================================
# Stage 2 — DESCRIPTIVE ANALYSIS
# Input : audit_clean_dedup.csv  (output of stages 1, 1b, 1c)
# Output: stage2_tables.xlsx  and  fig1..fig5 PNG (300 dpi) in ./stage2/
#
# Main cohort = include_main == True (audiogram <= 365 days before fitting).
# Excluded ears are described only for comparison (sensitivity set).
# Units: thresholds dB HL; gains and adjustments dB.
# Adjustment = audiologist-set gain - NAL-NL2 default gain (the residual target).
# Group comparisons are DESCRIPTIVE: 95% CIs come from a patient-level cluster
# bootstrap (ears of one patient are resampled together). No hypothesis tests
# at this stage.
# =============================================================================
import os, sys, platform, random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED)
rng = np.random.default_rng(SEED)
print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| matplotlib", matplotlib.__version__, "|", platform.platform())

OUT = "stage2"; os.makedirs(OUT, exist_ok=True)
df_all = pd.read_csv("audit_clean_dedup.csv")
df = df_all[df_all.include_main].copy()
exc = df_all[~df_all.include_main].copy()

FREQ_LAB = ["250", "500", "1K", "2K", "4K", "8K"]
AG = [f"AudioGram {f}" for f in FREQ_LAB]
NR = ["AC_NR_250", "AC_NR_500", "AC_NR_1000", "AC_NR_2000", "AC_NR_4000", "AC_NR_8000"]
LEVELS, BANDS = ["50", "65", "80"], ["310", "850", "1.5K", "2.5K", "3.6K", "6.7K"]
BAND_HZ = ["310 Hz", "850 Hz", "1.5 kHz", "2.5 kHz", "3.6 kHz", "6.7 kHz"]
AUD = [f"Gain{l}_{b}" for l in LEVELS for b in BANDS]
DEF = [c + "D" for c in AUD]
ADJ = [f"Adj{l}_{b}" for l in LEVELS for b in BANDS]
for a, d, r in zip(AUD, DEF, ADJ):
    df[r] = df[a] - df[d]; df_all[r] = df_all[a] - df_all[d]

# Ordered categories used in every table and figure
CLARK = ["Mild", "Moderate", "Moderately severe", "Severe", "Profound"]
LOSS = ["Sensorineural", "Mixed", "Conductive", "BC not available"]
DEVICE = ["RIC", "BTE power (UP)", "Other (CIC/ITE/other)"]
AGEGRP = ["18-44", "45-59", "60-74", "75+"]
for d in (df, df_all, exc):
    d["age_group"] = pd.cut(d.Age, [17, 44, 59, 74, 200], labels=AGEGRP)
    d["scout"] = d["scout version"].str.replace("HANSATON scout ", "", regex=False)
SCOUT = ["5.4.0", "5.7.0", "5.10.0"]

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def msd(x):  return f"{np.mean(x):.1f} ({np.std(x, ddof=1):.1f})"
def miqr(x):
    q = np.percentile(x, [25, 50, 75]); return f"{q[1]:.0f} [{q[0]:.0f}-{q[2]:.0f}]"
def npct(n, N): return f"{n} ({100*n/N:.1f}%)"

def cluster_boot_mean(values, ids, B=2000):
    """Mean and 95% percentile CI, resampling patients (clusters) with replacement."""
    s = pd.DataFrame({"v": values, "id": ids})
    g = s.groupby("id")["v"].agg(["sum", "count"])
    sums, cnts = g["sum"].to_numpy(), g["count"].to_numpy()
    k = len(g)
    idx = rng.integers(0, k, size=(B, k))
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    return s.v.mean(), *np.percentile(boots, [2.5, 97.5])

# ----------------------------------------------------------------------------
# Table 1 — cohort characteristics (main, excluded, all)
# ----------------------------------------------------------------------------
def characteristics(d):
    pt = d.drop_duplicates("ID")
    N, P = len(d), len(pt)
    rows = {
        "Patients, n": str(P),
        "Ears, n": str(N),
        "Bilateral fittings, patients": npct(int((d.groupby("ID").size() == 2).sum()), P),
        "Age at fitting, years, mean (SD) [patients]": msd(pt.Age),
        "Age at fitting, years, median [IQR] [patients]": miqr(pt.Age),
        "Female, patients": npct(int((pt.Sex == "Female").sum()), P),
        "Right ear": npct(int((d["Ear Type"] == "Right").sum()), N),
        "PTA 0.5/1/2 kHz, dB HL, mean (SD)": msd(d["PTA Score"]),
    }
    for c in CLARK:  rows[f"Clark grade: {c}"] = npct(int((d.clark_grade == c).sum()), N)
    for c in LOSS:   rows[f"Loss type: {c}"] = npct(int((d.loss_type_clinical == c).sum()), N)
    for c in DEVICE: rows[f"Device: {c}"] = npct(int((d.device_family == c).sum()), N)
    rows["Device: myChoice variant"] = npct(int(d.mychoice.sum()), N)
    for c in SCOUT:  rows[f"Fitting software: scout {c}"] = npct(int((d.scout == c).sum()), N)
    rows["Ears with >=1 AC no-response frequency"] = npct(int(d[NR].any(axis=1).sum()), N)
    rows["Audiogram-to-fitting gap, days, median [IQR]"] = miqr(d["Days audiogram to fitting"])
    rows["Same-day audiogram and fitting"] = npct(int((d["Days audiogram to fitting"] == 0).sum()), N)
    fd = pd.to_datetime(d.fitting_date)
    rows["Fitting period"] = f"{fd.min():%b %Y} - {fd.max():%b %Y}"
    return pd.Series(rows)

t1 = pd.DataFrame({"Main cohort": characteristics(df),
                   "Excluded (gap > 365 d)": characteristics(exc),
                   "All ears": characteristics(df_all)})
t1.index.name = "Characteristic"

# ----------------------------------------------------------------------------
# Table 2 — audiogram by frequency (dB HL)
# ----------------------------------------------------------------------------
t2 = pd.DataFrame({
    "Frequency (Hz)": ["250", "500", "1000", "2000", "4000", "8000"],
    "Mean (SD), dB HL": [msd(df[c]) for c in AG],
    "Median [IQR], dB HL": [miqr(df[c]) for c in AG],
    "Range, dB HL": [f"{df[c].min()}-{df[c].max()}" for c in AG],
    "AC no response, ears": [npct(int(df[n].sum()), len(df)) for n in NR],
})
t2b = df.groupby("loss_type_clinical")[AG].mean().reindex(LOSS).round(1)
t2b.columns = [f"{f} Hz" for f in ["250", "500", "1000", "2000", "4000", "8000"]]
t2b.insert(0, "Ears, n", df.loss_type_clinical.value_counts().reindex(LOSS).values)
t2b.index.name = "Mean threshold (dB HL) by loss type"

# ----------------------------------------------------------------------------
# Table 3 — gains and adjustment per target (dB); NAL-NL2 baseline error
# ----------------------------------------------------------------------------
rows = []
for l in LEVELS:
    for b, bhz in zip(BANDS, BAND_HZ):
        a, d, r = df[f"Gain{l}_{b}"], df[f"Gain{l}_{b}D"], df[f"Adj{l}_{b}"]
        rows.append({
            "Input level (dB SPL)": l, "Band": bhz,
            "Audiologist gain, mean (SD), dB": msd(a),
            "NAL-NL2 default, mean (SD), dB": msd(d),
            "Adjustment, mean (SD), dB": msd(r),
            "Adjustment, median [IQR], dB": miqr(r),
            "Adjustment range, dB": f"{r.min()} to {r.max()}",
            "Unchanged (adj = 0)": f"{100*(r == 0).mean():.1f}%",
            "Within +/-3 dB": f"{100*(r.abs() <= 3).mean():.1f}%",
            "Adjusted upward": f"{100*(r > 0).mean():.1f}%",
            "NAL-NL2 baseline MAE, dB": round(r.abs().mean(), 2),
            "NAL-NL2 baseline RMSE, dB": round(np.sqrt((r**2).mean()), 2),
        })
t3 = pd.DataFrame(rows)
R = df[ADJ].to_numpy()
overall = {"MAE over 18 targets, dB": round(np.abs(R).mean(), 2),
           "RMSE over 18 targets, dB": round(np.sqrt((R**2).mean()), 2),
           "Ears with every target unchanged": int((R == 0).all(1).sum()),
           "Ears with mean adjustment > 0": npct(int((R.mean(1) > 0).sum()), len(df))}
t3_overall = pd.Series(overall, name="Value").to_frame()

# ----------------------------------------------------------------------------
# Table 4 — mean adjustment (all 18 targets averaged per ear) by subgroup,
#           with patient-cluster bootstrap 95% CI
# ----------------------------------------------------------------------------
df["mean_adj"] = R.mean(1)
df["mae_default"] = np.abs(R).mean(1)
subgroups = [("Device family", "device_family", DEVICE), ("Loss type", "loss_type_clinical", LOSS),
             ("Clark grade", "clark_grade", CLARK), ("Fitting software", "scout", SCOUT),
             ("Age group (years)", "age_group", AGEGRP), ("Sex", "Sex", ["Male", "Female"]),
             ("Ear", "Ear Type", ["Right", "Left"])]
rows = []
for gname, col, levels in subgroups:
    for lev in levels:
        s = df[df[col].astype(str) == lev]
        if len(s) == 0: continue
        m, lo, hi = cluster_boot_mean(s.mean_adj.to_numpy(), s.ID.to_numpy())
        rows.append({"Factor": gname, "Level": lev, "Ears": len(s), "Patients": s.ID.nunique(),
                     "Mean adjustment, dB": round(m, 2), "95% CI low": round(lo, 2), "95% CI high": round(hi, 2),
                     "NAL-NL2 MAE, dB": round(s.mae_default.mean(), 2),
                     "Note": "n < 30: interpret with caution" if len(s) < 30 else ""})
m, lo, hi = cluster_boot_mean(df.mean_adj.to_numpy(), df.ID.to_numpy())
rows.insert(0, {"Factor": "All", "Level": "Main cohort", "Ears": len(df), "Patients": df.ID.nunique(),
                "Mean adjustment, dB": round(m, 2), "95% CI low": round(lo, 2), "95% CI high": round(hi, 2),
                "NAL-NL2 MAE, dB": round(df.mae_default.mean(), 2), "Note": ""})
t4 = pd.DataFrame(rows)

# ----------------------------------------------------------------------------
# Table 5 — Spearman correlation: thresholds / age vs adjustment per target
# ----------------------------------------------------------------------------
pred = AG + ["Age", "abg_max_dB"]
corr = pd.DataFrame({r: [df[[p, r]].dropna().corr(method="spearman").iloc[0, 1] for p in pred] for r in ADJ},
                    index=[f"Threshold {f} Hz" for f in ["250", "500", "1000", "2000", "4000", "8000"]]
                          + ["Age", "Max ABG 0.5-2 kHz"]).round(2)

# ----------------------------------------------------------------------------
# Table 6 — within-patient agreement of adjustments (bilateral patients)
# ----------------------------------------------------------------------------
bil = df[df.ID.isin(df.ID.value_counts()[lambda s: s == 2].index)]
wide = bil.pivot(index="ID", columns="Ear Type", values="mean_adj")
same_dev = bil.groupby("ID").device_family.nunique().eq(1)
t6 = pd.DataFrame({
    "Bilateral patients": [len(wide)],
    "Spearman r, right vs left mean adjustment": [round(wide.Right.corr(wide.Left, method="spearman"), 2)],
    "Median |right - left| mean adjustment, dB": [round((wide.Right - wide.Left).abs().median(), 2)],
    "Same device family both ears": [npct(int(same_dev.sum()), len(same_dev))],
})

with pd.ExcelWriter(f"{OUT}/stage2_tables.xlsx") as xw:
    t1.to_excel(xw, sheet_name="T1 Cohort")
    t2.to_excel(xw, sheet_name="T2 Audiogram", index=False)
    t2b.to_excel(xw, sheet_name="T2b Audiogram by loss type")
    t3.to_excel(xw, sheet_name="T3 Gains & adjustment", index=False)
    t3_overall.to_excel(xw, sheet_name="T3b Baseline overall")
    t4.to_excel(xw, sheet_name="T4 Adjustment by subgroup", index=False)
    corr.to_excel(xw, sheet_name="T5 Spearman correlations")
    t6.to_excel(xw, sheet_name="T6 Inter-ear agreement", index=False)

print(t1.to_string()); print(t3_overall.to_string()); print(t4.to_string(index=False)); print(t6.to_string(index=False))

# ----------------------------------------------------------------------------
# Figures — print style, 300 dpi, units on every axis
# ----------------------------------------------------------------------------
INK, MUTED, GRID, AXIS = "#0b0b0b", "#5c5c5c", "#e7e7e7", "#c2c2c2"
C = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]       # categorical slots, fixed order
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False})
x = np.arange(6)

# Fig 1 — mean audiogram by loss type
fig, ax = plt.subplots(figsize=(6.3, 4.2))
for c, lev in zip(C, LOSS):
    s = df[df.loss_type_clinical == lev]
    y = s[AG].mean().to_numpy()
    ax.plot(x, y, color=c, lw=2, marker="o", ms=5, label=f"{lev} (n = {len(s)})")
ax.set_xticks(x, ["250", "500", "1000", "2000", "4000", "8000"])
ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Air-conduction threshold (dB HL)")
ax.set_ylim(110, 20); ax.legend(loc="lower left", fontsize=8)
ax.set_title("Mean audiogram by hearing-loss type, main cohort", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_audiogram_by_loss_type.png", dpi=300); plt.close(fig)

# Fig 2 — audiologist vs NAL-NL2 default gain, per input level
fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True)
for ax, l in zip(axes, LEVELS):
    a = df[[f"Gain{l}_{b}" for b in BANDS]].mean().to_numpy()
    d = df[[f"Gain{l}_{b}D" for b in BANDS]].mean().to_numpy()
    ax.plot(x, d, color=C[0], lw=2, marker="o", ms=5, label="NAL-NL2 default")
    ax.plot(x, a, color=C[1], lw=2, marker="o", ms=5, label="Audiologist-set")
    ax.set_xticks(x, ["310", "850", "1.5k", "2.5k", "3.6k", "6.7k"])
    ax.set_title(f"Input {l} dB SPL", loc="left", fontsize=9, color=INK)
    ax.set_xlabel("Fitting band (Hz)")
axes[0].set_ylabel("Mean gain (dB)"); axes[2].legend(loc="lower right", fontsize=8)
fig.suptitle("Mean prescribed vs audiologist-set gain, main cohort", x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_gain_default_vs_audiologist.png", dpi=300); plt.close(fig)

# Fig 3 — distribution of adjustment per target
fig, axes = plt.subplots(1, 3, figsize=(9, 3.6), sharey=True)
for ax, l in zip(axes, LEVELS):
    data = [df[f"Adj{l}_{b}"].to_numpy() for b in BANDS]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                    flierprops=dict(marker="o", ms=2, mfc=MUTED, mec="none", alpha=0.5),
                    medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=MUTED),
                    capprops=dict(color=MUTED), boxprops=dict(edgecolor=C[0]))
    for p in bp["boxes"]: p.set_facecolor("#b6d5f8")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(1, 7), ["310", "850", "1.5k", "2.5k", "3.6k", "6.7k"])
    ax.set_title(f"Input {l} dB SPL", loc="left", fontsize=9, color=INK); ax.set_xlabel("Fitting band (Hz)")
axes[0].set_ylabel("Adjustment: audiologist - NAL-NL2 (dB)")
fig.suptitle("Audiologist adjustment to NAL-NL2 default gain, main cohort", x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_adjustment_distribution.png", dpi=300); plt.close(fig)

# Fig 4 — mean adjustment by subgroup with cluster-bootstrap 95% CI
t4p = t4[t4.Factor != "All"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6.3, 7.2))
ypos, labels, y = [], [], 0
for f in t4p.Factor.unique():
    labels.append((y, f, True)); y += 1
    for _, r in t4p[t4p.Factor == f].iterrows():
        ypos.append(y); labels.append((y, f"   {r.Level} (n = {r.Ears})", False)); y += 1
    y += 0.4
ax.errorbar(t4p["Mean adjustment, dB"], ypos,
            xerr=[t4p["Mean adjustment, dB"] - t4p["95% CI low"], t4p["95% CI high"] - t4p["Mean adjustment, dB"]],
            fmt="o", color=C[0], ms=5, elinewidth=1.5, capsize=0)
ax.axvline(t4.iloc[0]["Mean adjustment, dB"], color=MUTED, lw=0.8, ls="--")
ax.text(t4.iloc[0]["Mean adjustment, dB"], -0.9, " cohort mean", color=MUTED, fontsize=8, va="center")
ax.set_yticks([p for p, _, _ in labels], [t for _, t, _ in labels])
for tick, (_, _, hdr) in zip(ax.get_yticklabels(), labels):
    tick.set_fontweight("bold" if hdr else "normal"); tick.set_color(INK if hdr else MUTED)
ax.set_ylim(y, -1.5); ax.grid(axis="y", visible=False)
ax.set_xlabel("Mean adjustment over 18 targets (dB)\nwith 95% CI, patient-cluster bootstrap")
ax.set_title("Audiologist adjustment by subgroup, main cohort", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_adjustment_by_subgroup.png", dpi=300); plt.close(fig)

# Fig 5 — Spearman correlation heatmap (diverging blue-gray-red)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f5a3a3", "#c0282b"])
fig, ax = plt.subplots(figsize=(9, 3.8))
im = ax.imshow(corr.to_numpy(), cmap=cmap, vmin=-0.6, vmax=0.6, aspect="auto")
ax.set_xticks(range(18), [f"{l}/{b}" for l in LEVELS for b in ["310", "850", "1.5k", "2.5k", "3.6k", "6.7k"]],
              rotation=60, ha="right", fontsize=7)
ax.set_yticks(range(len(corr)), corr.index, fontsize=8)
for i in range(corr.shape[0]):
    for j in range(corr.shape[1]):
        v = corr.iat[i, j]
        if abs(v) >= 0.3: ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                                  color="white" if abs(v) >= 0.45 else INK)
ax.grid(False)
ax.set_xlabel("Adjustment target (input level dB SPL / band Hz)")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("Spearman rho", fontsize=8)
ax.set_title("Correlation of audiologist adjustment with audiogram, age and air-bone gap "
             "(values shown where |rho| >= 0.30)", loc="left", fontsize=9, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_correlation_heatmap.png", dpi=300); plt.close(fig)

print(f"\nSaved {OUT}/stage2_tables.xlsx and 5 figures")
