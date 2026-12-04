# =============================================================================
# Summary figures of the Colab run (1 Dec 2026; pandas 2.2.3, scikit-learn 1.6.1,
# torch 2.14.1; seeds 42, 1, 2, 3, 4). Values are transcribed from run_log of
# that run (stages 4, 5, 7, 9, 10, 11). Neural-model values = mean of 5 seeds
# unless a figure says "seed 42".
# Output: figA ... figG, 300 dpi PNG, in folder figures_colab/
# =============================================================================
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "figures_colab"; os.makedirs(OUT, exist_ok=True)

# colours: one accent for FAMGain-Net, quiet greys for the rest
ACC, MLPC, RIDC, GREY, LIGHT, INK, MUTED = "#257de0", "#f47230", "#00a383", "#8c8c8c", "#cfcfcf", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight"})

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png"); plt.close(fig); print("saved", name)

# ---------------------------------------------------------------- data (Colab run)
per_seed = {  # MAE over 18 targets, dB, seeds 42, 1, 2, 3, 4
    "MLP": [4.68, 4.71, 4.70, 4.69, 4.66],
    "Wide&Deep": [4.72, 4.75, 4.69, 4.69, 4.69],
    "FAMGain-Net": [4.77, 4.67, 4.67, 4.71, 4.69],
}
mae = {"NAL-NL2 default": 7.72, "Gradient boosting": 4.97, "Ridge": 4.77,
       "Wide&Deep": 4.71, "MLP": 4.69, "FAMGain-Net": 4.70}
level_order = {"Gradient boosting": 31.3, "Ridge": 16.4, "Wide&Deep": 12.5, "MLP": 7.8,
               "FAMGain without\nmonotone assembly": 1.3, "NAL-NL2 default": 0.8, "FAMGain-Net": 0.0}
AUDIOLOGIST_LEVEL_ORDER = 1.0      # observed audiologist gains, stage 7 (7 of 706 ears)
GRADES = ["Mild\n(53)", "Moderate\n(220)", "Moderately\nsevere (225)", "Severe\n(150)", "Profound\n(58)"]
by_grade = {"NAL-NL2 default": [3.66, 5.46, 7.06, 10.67, 14.91], "Ridge": [3.39, 4.01, 4.66, 5.68, 6.95],
            "MLP": [3.03, 3.94, 4.67, 5.62, 6.69], "FAMGain-Net": [2.93, 3.88, 4.68, 5.78, 6.76]}
cov_adaptive = [95, 90, 90, 87, 89]   # 90% intervals, seed 42, stage 10
cov_constant = [97, 94, 92, 84, 80]
triage = {0: 4.77, 10: 4.58, 20: 4.32, 30: 4.12}   # % ears flagged -> FAMGain MAE in the rest, seed 42

# ---------------------------------------------------------------- A: MAE by model
order = ["NAL-NL2 default", "Gradient boosting", "Ridge", "Wide&Deep", "MLP", "FAMGain-Net"]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
y = np.arange(len(order))[::-1]
cols = [LIGHT if m == "NAL-NL2 default" else (ACC if m == "FAMGain-Net" else GREY) for m in order]
ax.barh(y, [mae[m] for m in order], color=cols, height=0.55)
for yi, m in zip(y, order):
    xr = max(per_seed[m]) if m in per_seed else mae[m]
    ax.text(xr + 0.08, yi, f"{mae[m]:.2f}", va="center", color=INK, fontsize=9.5)
    if m in per_seed:
        ax.plot([min(per_seed[m]), max(per_seed[m])], [yi, yi], color=INK, lw=1.2)
ax.set_yticks(y, order); ax.set_xlim(0, 8.6); ax.set_xlabel("Mean absolute error vs audiologist gains, dB")
ax.set_title("All learned models are about 3 dB closer to the audiologist than NAL-NL2")
fig.text(0.01, -0.1, "Neural models: mean of 5 seeds; black line = range over seeds. 706 ears, 465 patients, patient-grouped 5-fold CV.",
         fontsize=8, color=MUTED)
save(fig, "figA_mae_by_model")

# ---------------------------------------------------------------- B: seeds overlap
fig, ax = plt.subplots(figsize=(7.2, 2.9))
models = ["MLP", "Wide&Deep", "FAMGain-Net"]
for i, m in enumerate(models):
    yy = np.full(5, len(models) - 1 - i) + np.linspace(-0.12, 0.12, 5)
    c = ACC if m == "FAMGain-Net" else GREY
    ax.scatter(per_seed[m], yy, s=46, color=c, edgecolor="white", linewidth=1.5, zorder=3)
    mu = np.mean(per_seed[m]); ax.plot([mu, mu], [len(models) - 1 - i - 0.25, len(models) - 1 - i + 0.25], color=INK, lw=1.6)
    ax.text(4.795, len(models) - 1 - i, f"mean {mu:.2f}", va="center", fontsize=9, color=INK)
ax.axvline(mae["Ridge"], color=RIDC, lw=1.2, ls="--"); ax.text(mae["Ridge"], 2.55, "Ridge 4.77", color=RIDC, fontsize=9, ha="center")
ax.set_yticks(range(len(models)), models[::-1]); ax.set_xlim(4.62, 4.84); ax.set_ylim(-0.5, 2.8)
ax.set_xlabel("MAE, dB (each dot = one seed)")
ax.set_title("Across 5 seeds the neural models overlap: equivalent accuracy")
save(fig, "figB_seed_overlap")

# ---------------------------------------------------------------- C: level-order violations
fig, ax = plt.subplots(figsize=(7.2, 3.5))
names = list(level_order); y = np.arange(len(names))[::-1]
cols = [ACC if n == "FAMGain-Net" else GREY for n in names]
ax.barh(y, [level_order[n] for n in names], color=cols, height=0.55)
for yi, n in zip(y, names):
    v = level_order[n]; ax.text(max(v, AUDIOLOGIST_LEVEL_ORDER) + 0.5, yi, f"{v:.1f}%", va="center", fontsize=9.5, color=INK)
ax.axvline(AUDIOLOGIST_LEVEL_ORDER, color=INK, lw=1, ls=":")
ax.text(AUDIOLOGIST_LEVEL_ORDER + 0.4, len(names) - 0.35, "audiologists 1.0%", fontsize=8.5, color=INK)
ax.set_yticks(y, names); ax.set_xlim(0, 36); ax.set_ylim(-0.6, len(names) - 0.1)
ax.set_xlabel("Ears where predicted gain rises with input level, %")
ax.set_title("FAMGain-Net never predicts more gain for louder input")
save(fig, "figC_level_order_violations")

# ---------------------------------------------------------------- D: accuracy vs plausibility
pts = {"Gradient boosting": (31.3, 4.97), "Ridge": (16.4, 4.77), "Wide&Deep": (12.5, 4.71), "MLP": (7.8, 4.69),
       "FAMGain without monotone assembly": (1.3, 4.68), "FAMGain-Net": (0.0, 4.70)}
offs = {"Gradient boosting": (-1, 0.012, "right"), "Ridge": (0, 0.014, "center"), "Wide&Deep": (0, 0.014, "center"),
        "MLP": (0.9, 0.0, "left"), "FAMGain without monotone assembly": (1.0, -0.016, "left"), "FAMGain-Net": (-1.0, 0.014, "left")}
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for n, (x, yv) in pts.items():
    c = ACC if n == "FAMGain-Net" else GREY
    ax.scatter(x, yv, s=70 if n == "FAMGain-Net" else 50, color=c, edgecolor="white", linewidth=2, zorder=3)
    dx, dy, ha = offs[n]; ax.text(x + dx, yv + dy, n, ha=ha, va="center", fontsize=9, color=INK if n == "FAMGain-Net" else MUTED,
                                  fontweight="bold" if n == "FAMGain-Net" else "normal")
ax.set_xlim(-2, 35); ax.set_ylim(4.6, 5.02)
ax.set_xlabel("Ears with level-order violation, %  (lower is better)"); ax.set_ylabel("MAE, dB  (lower is better)")
ax.set_title("Same accuracy as the other neural models, without implausible gains")
ax.text(-1.5, 4.61, "best corner", fontsize=8.5, color=ACC, style="italic")
save(fig, "figD_accuracy_vs_plausibility")

# ---------------------------------------------------------------- E: by Clark grade
fig, ax = plt.subplots(figsize=(7.2, 3.9))
x = np.arange(len(GRADES))
style = {"NAL-NL2 default": (LIGHT, "--", 1.8), "Ridge": (RIDC, "-", 1.6), "MLP": (MLPC, "-", 1.6), "FAMGain-Net": (ACC, "-", 2.4)}
for m, v in by_grade.items():
    c, ls, lw = style[m]; ax.plot(x, v, color=c if m != "NAL-NL2 default" else GREY, ls=ls, lw=lw, marker="o", ms=5,
                                  markeredgecolor="white", zorder=3 if m == "FAMGain-Net" else 2)
lab_y = {"NAL-NL2 default": 14.91, "Ridge": 7.7, "MLP": 5.85, "FAMGain-Net": 6.78}
for m, yy in lab_y.items():
    c = style[m][0] if m != "NAL-NL2 default" else GREY
    ax.text(4.12, yy, m, va="center", fontsize=9, color=c, fontweight="bold" if m == "FAMGain-Net" else "normal")
ax.set_xticks(x, GRADES); ax.set_xlim(-0.2, 5.1); ax.set_ylim(0, 16.5)
ax.set_ylabel("MAE, dB"); ax.set_xlabel("Clark grade (ears)")
ax.set_title("The improvement over NAL-NL2 grows with severity: 0.7 dB mild, 8 dB profound")
save(fig, "figE_mae_by_clark_grade")

# ---------------------------------------------------------------- F: coverage by grade
fig, ax = plt.subplots(figsize=(7.2, 3.5))
w = 0.36
ax.bar(x - w / 2, cov_constant, w, color=LIGHT, label="Constant-width intervals")
ax.bar(x + w / 2, cov_adaptive, w, color=ACC, label="Adaptive intervals (FAMGain-Net)")
for xi, a, c in zip(x, cov_adaptive, cov_constant):
    ax.text(xi - w / 2, c + 0.6, f"{c}", ha="center", fontsize=8.5, color=MUTED)
    ax.text(xi + w / 2, a + 0.6, f"{a}", ha="center", fontsize=8.5, color=INK)
ax.axhline(90, color=INK, lw=1, ls=":"); ax.text(5.05, 90.6, "target 90%", fontsize=8.5, color=INK, ha="right")
ax.set_xticks(x, GRADES); ax.set_ylim(70, 107); ax.set_xlim(-0.6, 5.1); ax.set_ylabel("Coverage, % of gains inside interval")
ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
ax.set_title("Adaptive intervals hold about 90% coverage in every severity grade")
ax.text(0, -0.3, "Seed 42. Constant intervals over-cover mild losses and under-cover profound ones.",
        fontsize=8, color=MUTED, transform=ax.transAxes)
save(fig, "figF_coverage_by_grade")

# ---------------------------------------------------------------- G: triage
fig, ax = plt.subplots(figsize=(7.2, 3.2))
k, v = list(triage), list(triage.values())
ax.plot(k, v, color=ACC, lw=2.2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=2)
for a, b in zip(k, v):
    ax.text(a, b + 0.05, f"{b:.2f}", ha="center", fontsize=9.5, color=INK)
ax.set_xticks(k, [f"{a}%" for a in k]); ax.set_ylim(3.9, 5.0); ax.set_xlim(-3, 33)
ax.set_xlabel("Ears flagged as difficult (widest predicted intervals)"); ax.set_ylabel("MAE of the remaining ears, dB")
ax.set_title("Flagging the hardest 20% of ears lowers the error in the rest to 4.3 dB")
ax.text(0, -0.36, "Seed 42. 82% of the ears flagged at 20% are severe or profound.", fontsize=8, color=MUTED, transform=ax.transAxes)
save(fig, "figG_triage")
