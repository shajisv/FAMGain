# =============================================================================
# Stage 7 — CLINICAL SANITY CHECKS ON PREDICTIONS (diagnostics only)
# Decision on record: constraints are NOT enforced on predictions (earlier work
# showed enforcing them post-prediction degraded accuracy). This stage only
# reports how often predicted gain sets break plausibility rules, side by side
# with the same rates in the audiologist-set and NAL-NL2 default gains.
#
# Gains predicted on a continuous scale are rounded to the nearest 1 dB, as the
# fitting software stores whole-dB values, before every check.
# Checks (per ear, per band; 3 input levels x 6 bands):
#   C1 Level order: gain should not rise with input level (G50 >= G65 >= G80)
#   C2 Implied compression ratio 50->80 dB SPL: CR = 30 / (30 + G80 - G50);
#      CR < 1 means expansion. Distribution compared with the clinical sets.
#   C3 Negative gain at 50 or 65 dB SPL input
#   C4 Gain above the highest audiologist-set gain seen for that device family
#      and target in the cohort + 5 dB (proxy: device maximum gain not in data)
#   C5 Jagged shape: adjacent-band difference larger than the 99th percentile
#      seen in audiologist-set gains
# =============================================================================
import os, sys, platform
import numpy as np
import pandas as pd

print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__, "|", platform.platform())
OUT = "stage7"; os.makedirs(OUT, exist_ok=True)

d = pd.read_csv("stage3/features.csv")
d = d[d.include_main].reset_index(drop=True)
dev = pd.read_csv("audit_clean_dedup.csv").loc[lambda x: x.include_main, "device_family"].reset_index(drop=True)
AUD = [c for c in d.columns if c.startswith("aud_")]
NAL = [c for c in d.columns if c.startswith("nal_")]
o4, o5 = pd.read_csv("stage4/oof_predictions.csv"), pd.read_csv("stage5/oof_predictions_deep.csv")
assert (o4.ID.to_numpy() == d.ID.to_numpy()).all() and (o5.ID.to_numpy() == d.ID.to_numpy()).all()

SETS = {"Audiologist-set (observed)": d[AUD].to_numpy(float),
        "NAL-NL2 default": d[NAL].to_numpy(float),
        "Ridge (predicted)": np.rint(o4[[f"Ridge residual|{c}" for c in AUD]].to_numpy()),
        "MLP (predicted)": np.rint(o5[[f"MLP residual|{c}" for c in AUD]].to_numpy())}
BANDS = ["310", "850", "1.5K", "2.5K", "3.6K", "6.7K"]
obs = SETS["Audiologist-set (observed)"]

# Device-specific ceiling (proxy) and jaggedness threshold from observed gains
ceil = pd.DataFrame(obs).groupby(dev.to_numpy()).max().reindex(dev.to_numpy()).to_numpy() + 5
steps_obs = np.abs(np.diff(obs.reshape(-1, 3, 6), axis=2))
jag_thr = np.percentile(steps_obs, 99)

rows, cr_rows = [], []
for name, G in SETS.items():
    g = G.reshape(-1, 3, 6)                       # ear x level(50,65,80) x band
    c1 = (g[:, 0, :] < g[:, 1, :]) | (g[:, 1, :] < g[:, 2, :])
    cr = 30.0 / (30.0 + g[:, 2, :] - g[:, 0, :])
    c2 = cr < 1
    c3 = (g[:, 0:2, :] < 0).any(axis=1)
    c4 = (G > ceil).reshape(-1, 3, 6).any(axis=1)
    c5 = (np.abs(np.diff(g, axis=2)) > jag_thr).any(axis=1)
    for label, m in [("C1 Gain rises with input level", c1), ("C2 Expansion (CR < 1), 50->80 dB", c2),
                     ("C3 Negative gain at 50/65 dB input", c3),
                     ("C4 Above device-family ceiling proxy", c4),
                     (f"C5 Adjacent-band step > {jag_thr:.0f} dB", np.pad(c5, ((0, 0), (0, 1))))]:
        rows.append({"Check": label, "Gain set": name,
                     "Ears with >= 1 violation": f"{int(m.any(1).sum())} ({100*m.any(1).mean():.1f}%)",
                     "Band cells violating": f"{int(m.sum())} of {m.size if not label.startswith('C5') else c5.size}"})
    for j, b in enumerate(BANDS):
        q = np.percentile(cr[:, j], [5, 25, 50, 75, 95])
        cr_rows.append({"Gain set": name, "Band (Hz)": b, "CR P5": q[0], "CR P25": q[1], "Median CR": q[2],
                        "CR P75": q[3], "CR P95": q[4]})
t = pd.DataFrame(rows)
tw = t.pivot(index="Check", columns="Gain set", values="Ears with >= 1 violation")[list(SETS)]
tcr = pd.DataFrame(cr_rows).round(2)
tcr_w = tcr.pivot(index="Band (Hz)", columns="Gain set", values="Median CR").reindex(BANDS)[list(SETS)]

# Which ears break C1 in the Ridge predictions, and do the audiologists' gains break it too?
g_r = SETS["Ridge (predicted)"].reshape(-1, 3, 6); g_o = obs.reshape(-1, 3, 6)
v_r = ((g_r[:, 0] < g_r[:, 1]) | (g_r[:, 1] < g_r[:, 2])).any(1)
v_o = ((g_o[:, 0] < g_o[:, 1]) | (g_o[:, 1] < g_o[:, 2])).any(1)
agree = pd.crosstab(pd.Series(v_r, name="Ridge breaks C1"), pd.Series(v_o, name="Audiologist breaks C1"))

with pd.ExcelWriter(f"{OUT}/stage7_sanity_checks.xlsx") as xw:
    tw.to_excel(xw, sheet_name="Summary (ears)")
    t.to_excel(xw, sheet_name="Detail", index=False)
    tcr_w.to_excel(xw, sheet_name="Median CR by band")
    tcr.to_excel(xw, sheet_name="CR distribution", index=False)
    agree.to_excel(xw, sheet_name="C1 Ridge vs audiologist")
pd.set_option("display.width", 250)
print(f"jaggedness threshold (P99 of observed adjacent-band steps): {jag_thr:.1f} dB")
print(tw.to_string()); print(tcr_w.to_string()); print(agree.to_string())
print(t[t.Check.str.startswith("C1")][["Gain set", "Band cells violating"]].to_string(index=False))
