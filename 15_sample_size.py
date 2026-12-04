# =============================================================================
# Stage 15 — IS THE SAMPLE LARGE ENOUGH? (Riley et al. criteria, continuous outcomes)
#
# References (verified):
#   Riley RD, Snell KIE, Ensor J, Burke DL, Harrell FE Jr, Moons KGM, Collins GS.
#     Minimum sample size for developing a multivariable prediction model:
#     Part I - Continuous outcomes. Stat Med 2019;38(7):1262-1275.
#   Riley RD, Ensor J, Snell KIE, et al. Calculating the sample size required for
#     developing a clinical prediction model. BMJ 2020;368:m441.
#
# The minimum n is the largest n required by four criteria (Riley 2019, eqs 9-12):
#   (i)   expected uniform shrinkage S >= 0.9 (little overfitting)
#   (ii)  apparent minus adjusted R^2 <= 0.05
#   (iii) residual SD estimated within a multiplicative margin of error <= 1.1
#   (iv)  mean outcome (intercept) estimated precisely
#
# Applied separately to each of the 18 outcomes (the audiologist ADJUSTMENT,
# audiologist gain minus NAL-NL2 default, in dB), because that is what the
# models learn beyond NAL-NL2. Anticipated R^2 = the cross-validated R^2 of the
# ridge model for that outcome (stage 4). This is a POST-HOC check: the R^2
# comes from this same data, so report it as a check of adequacy, not as a
# sample size planned in advance.
#
# p = 46 candidate predictor parameters (all stage-3 features).
# Available n is given two ways: 465 patients (conservative, because the two
# ears of a patient are correlated, r ~ 0.77 in stage 14) and 706 ears.
#
# Limits: the criteria are derived for regression models. Neural networks have
# many more parameters than p and no equivalent formula exists; passing the
# criteria for p = 46 supports the ridge-level model and is a lower bound for
# the neural models, which is why stage 11 (seeds) and stage 13 (bootstrap)
# are also reported.
# =============================================================================
import sys, platform
import numpy as np
import pandas as pd
import scipy
from scipy.stats import chi2, t as tdist

print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scipy", scipy.__version__, "|", platform.platform())
import os; OUT = "stage15"; os.makedirs(OUT, exist_ok=True)

P_PARAM = 46
S_TARGET, DELTA_R2, MMOE_MAX = 0.9, 0.05, 1.1
CLIN_MARGIN_DB = 1.0        # intercept precision as +/- 1 dB: OUR choice, agree with supervisor
N_PAT, N_EAR = 465, 706

d = pd.read_csv("stage3/features.csv"); d = d[d.include_main].reset_index(drop=True)
AUD = [c for c in d.columns if c.startswith("aud_")]; ADJ = [c for c in d.columns if c.startswith("adj_")]
NAL = [c for c in d.columns if c.startswith("nal_")]
o4 = pd.read_csv("stage4/oof_predictions.csv"); assert (o4.ID.to_numpy() == d.ID.to_numpy()).all()
Yadj = d[ADJ].to_numpy(float)
Padj = o4[[f"Ridge residual|{c}" for c in AUD]].to_numpy() - d[NAL].to_numpy(float)   # predicted adjustment
assert np.allclose(Yadj, d[AUD].to_numpy(float) - d[NAL].to_numpy(float))

def n_shrinkage(r2, p, S=S_TARGET):
    """Smallest n with Riley eq. 9 shrinkage >= S."""
    for n in range(p + 3, 200000):
        inner = 1 - (r2 * (n - p - 1) + p) / (n - 1)
        if inner <= 0: continue
        if 1 + (p - 2) / (n * np.log(inner)) >= S: return n
    return np.nan

def n_optimism(r2, p, delta=DELTA_R2):
    return int(np.ceil(1 + p * (1 - r2) / delta))

def n_mmoe(p, m=MMOE_MAX):
    for n in range(p + 3, 100000):
        df = n - p - 1
        if np.sqrt(max(chi2.ppf(0.975, df) / df, df / chi2.ppf(0.025, df))) <= m: return n
    return np.nan

def n_intercept(sd, r2, p, margin):
    for n in range(p + 3, 1000000):
        if tdist.ppf(0.975, n - p - 1) * np.sqrt(sd**2 * (1 - r2) / n) <= margin: return n
    return np.nan

rows = []
for j, c in enumerate(ADJ):
    y, f = Yadj[:, j], Padj[:, j]
    r2 = 1 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    sd, mu = y.std(ddof=1), y.mean()
    n1, n2, n3 = n_shrinkage(r2, P_PARAM), n_optimism(r2, P_PARAM), n_mmoe(P_PARAM)
    n4c = n_intercept(sd, r2, P_PARAM, CLIN_MARGIN_DB)
    n4r = n_intercept(sd, r2, P_PARAM, 0.10 * abs(mu)) if abs(mu) > 0.5 else np.nan
    need = max(n1, n2, n3, n4c)
    rows.append({"Outcome (adjustment, dB)": c.replace("adj_", ""), "Mean, dB": round(mu, 2), "SD, dB": round(sd, 2),
                 "Anticipated R2 (ridge, CV)": round(r2, 3),
                 "(i) Shrinkage >= 0.9": n1, "(ii) R2 optimism <= 0.05": n2, "(iii) Residual SD MMOE <= 1.1": n3,
                 f"(iv) Mean within +/-{CLIN_MARGIN_DB} dB": n4c, "(iv) Mean within 10% (Riley guide)": n4r,
                 "Minimum n, criteria i-iv (+/-1 dB)": need,
                 f"Met by {N_PAT} patients": "Yes" if N_PAT >= need else "No",
                 f"Met by {N_EAR} ears": "Yes" if N_EAR >= need else "No"})
T = pd.DataFrame(rows)

worst = T.loc[T["Anticipated R2 (ridge, CV)"].idxmin()]
summary = pd.DataFrame({"Item": [
    "Candidate predictor parameters (p)", "Available: patients (conservative)", "Available: ears",
    "Anticipated R2 range over 18 outcomes", "Minimum n over 18 outcomes, largest (criteria i-iv, +/-1 dB)",
    "Outcome needing the largest n", f"Outcomes met with {N_PAT} patients", f"Outcomes met with {N_EAR} ears",
    "Criterion (ii) at the lowest R2", "Criterion (iii) alone (234 + p rule)"],
    "Value": [P_PARAM, N_PAT, N_EAR,
              f"{T['Anticipated R2 (ridge, CV)'].min():.3f} to {T['Anticipated R2 (ridge, CV)'].max():.3f}",
              int(T["Minimum n, criteria i-iv (+/-1 dB)"].max()),
              T.loc[T["Minimum n, criteria i-iv (+/-1 dB)"].idxmax(), "Outcome (adjustment, dB)"],
              f"{(T[f'Met by {N_PAT} patients'] == 'Yes').sum()} of 18", f"{(T[f'Met by {N_EAR} ears'] == 'Yes').sum()} of 18",
              int(worst["(ii) R2 optimism <= 0.05"]), int(n_mmoe(P_PARAM))]})

# how many parameters could the patient sample support at each outcome's R2? (criteria i and ii)
def max_p(r2, n):
    best = 0
    for p in range(2, n - 5):
        if n_shrinkage(r2, p) <= n and n_optimism(r2, p) <= n: best = p
        else: break
    return best
T["Largest p supported by 465 patients (i, ii)"] = [max_p(r, N_PAT) for r in T["Anticipated R2 (ridge, CV)"]]

# effective number of parameters of the ridge model actually used (penalisation lowers it below p)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
FEAT = [c for c in d.columns if c not in ADJ + AUD + ["ID", "fold", "include_main", "clark_grade"]]
Xs = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(d[FEAT]))
s2 = np.linalg.svd(Xs, compute_uv=False) ** 2 * 0.8          # training folds hold ~80% of ears
RIDGE_ALPHA = 100.0                                            # alpha chosen by inner CV (stage 4 log)
df_eff = (s2 / (s2 + RIDGE_ALPHA)).sum()
met_eff = int((T["Largest p supported by 465 patients (i, ii)"] >= df_eff).sum())
summary = pd.concat([summary, pd.DataFrame({"Item": [
    f"Ridge effective parameters at alpha = {RIDGE_ALPHA:g} (supplementary)",
    "Outcomes whose criteria (i, ii) 465 patients meet at that effective size"],
    "Value": [round(df_eff, 1), f"{met_eff} of 18"]})], ignore_index=True)

notes = pd.DataFrame({"Note": [
    "Riley RD et al. Stat Med 2019;38(7):1262-1275 (Part I, continuous outcomes): criteria and equations 9-12.",
    "Riley RD et al. BMJ 2020;368:m441: tutorial; minimum n = the largest n over the criteria.",
    "Outcome = audiologist adjustment (gain minus NAL-NL2 default). R2 for the direct gains is far higher and needs smaller n.",
    "Anticipated R2 = cross-validated ridge R2 from this data (post-hoc check, not a prospective calculation).",
    f"Criterion (iv) uses +/-{CLIN_MARGIN_DB} dB for the mean adjustment: a clinical choice to agree with the supervisor; "
    "Riley's 10%-of-the-mean guide is shown alongside and is very strict for small mean adjustments.",
    "Neural models have more parameters than p = 46; no closed-form criterion exists for them.",
    "Effective parameters of the penalised ridge model (sum of s^2/(s^2+alpha)) are supplementary: Riley's criteria are "
    "defined for candidate parameters, and penalisation does not by itself make a small sample adequate."]})
with pd.ExcelWriter(f"{OUT}/stage15_sample_size.xlsx") as xw:
    summary.to_excel(xw, sheet_name="Summary", index=False)
    T.to_excel(xw, sheet_name="Per outcome", index=False)
    notes.to_excel(xw, sheet_name="Notes", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(summary.to_string(index=False)); print(); print(T.to_string(index=False))
print(f"Saved {OUT}/stage15_sample_size.xlsx")
