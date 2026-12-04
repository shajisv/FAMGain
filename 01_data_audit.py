# =============================================================================
# Stage 1 — DATA AUDIT
# Thesis: Predicting Hearing Aid Gain Values for Enhancing Speech Intelligibility
#         Using Deep Learning Techniques (NISH fitting records)
#
# Input : Final_Database_For_Analysis27.11.2026.csv  (766 ears)
# Output: audit_clean.csv          typed data + derived audit columns + inclusion flag
#         audit_flags.xlsx         cohort flow, per-check summary, flagged records
#
# Decisions applied (agreed with Shaji, 27 Nov 2026):
#   * Ears with audiogram -> fitting gap > 365 days are EXCLUDED from the main
#     cohort but KEPT in the file (include_main = False) for sensitivity analysis.
#   * All hearing-loss types stay in one cohort; loss type / ABG become features.
#   * "BC not recorded or No Response" is kept as its own category.
#
# Nothing here modifies a value. The audit only types, checks and flags.
# Run in Colab: upload the CSV, set DATA_PATH, Runtime -> Run all.
# =============================================================================

import sys, platform, random
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED); np.random.seed(SEED)

print("Python", sys.version.split()[0], "| pandas", pd.__version__,
      "| numpy", np.__version__, "|", platform.platform())

DATA_PATH = "Final_Database_For_Analysis27.11.2026.csv"
MAX_GAP_DAYS = 365

df = pd.read_csv(DATA_PATH, dtype={"AC No Response freqs": str, "BC No Response freqs": str})
print(f"\nLoaded {df.shape[0]} rows x {df.shape[1]} columns")

# Excel re-saves turn the list "4000,8000" into the number 40,008,000, which would
# silently drop no-response flags and change the bone-conduction classification.
# Such cells are decoded back to their frequency list (the decoding must be unique,
# otherwise the script stops). Verified to reproduce the repaired master file exactly.
VALID_FREQ = ["125", "250", "500", "750", "1000", "1500", "2000", "3000", "4000", "6000", "8000", "12000"]

def _ascending_splits(digits):
    out = []
    def rec(i, prev, acc):
        if i == len(digits):
            out.append(acc); return
        for v in VALID_FREQ:
            if digits.startswith(v, i) and (prev is None or int(v) > prev):
                rec(i + len(v), int(v), acc + [v])
    rec(0, None, [])
    return out

def _fix_freq_list(val):
    if pd.isna(val):
        return val
    toks = [t.strip() for t in str(val).split(",")]
    if all(t in VALID_FREQ for t in toks):
        return ",".join(toks)
    sols = _ascending_splits(str(val).replace(",", "").replace(" ", ""))
    if len(sols) != 1:
        raise SystemExit(f"STOP: cannot decode no-response entry {val!r}. Use the repaired master file.")
    return ",".join(sols[0])

for col in ["AC No Response freqs", "BC No Response freqs"]:
    fixed = df[col].map(_fix_freq_list)
    n_fixed = int((fixed.fillna("") != df[col].fillna("")).sum())
    df[col] = fixed
    print(f"  {col}: {n_fixed} Excel-corrupted cells decoded" if n_fixed else f"  {col}: all entries valid")
if "Previous Fitting" in df:
    df["Previous Fitting"] = df["Previous Fitting"].astype("string").str.strip().replace("", pd.NA)

# ----------------------------------------------------------------------------
# Column groups
# ----------------------------------------------------------------------------
AG = ["AudioGram 250", "AudioGram 500", "AudioGram 1K",
      "AudioGram 2K", "AudioGram 4K", "AudioGram 8K"]               # dB HL
LEVELS, BANDS = ["50", "65", "80"], ["310", "850", "1.5K", "2.5K", "3.6K", "6.7K"]
AUD = [f"Gain{l}_{b}" for l in LEVELS for b in BANDS]               # audiologist-set, dB
DEF = [c + "D" for c in AUD]                                        # NAL-NL2 default, dB

flags = []   # one row per (ID, ear, check) for the review workbook
def flag(mask, check, detail_cols=()):
    sub = df.loc[mask, ["ID", "Ear Type", *detail_cols]].copy()
    sub.insert(2, "check", check)
    flags.append(sub)
    return int(mask.sum())

summary = []
def report(check, n, note=""):
    summary.append({"check": check, "n_ears": n, "note": note})
    print(f"  [{n:>4}] {check}" + (f" — {note}" if note else ""))

# ----------------------------------------------------------------------------
# 1. Structure and identifiers
# ----------------------------------------------------------------------------
print("\n1. STRUCTURE")
print(f"  unique patients (ID): {df.ID.nunique()}")
print(f"  ears per patient: {df.groupby('ID').size().value_counts().to_dict()}")
report("Exact duplicate rows", int(df.duplicated().sum()))
report("Same ID + same ear more than once", int(df.duplicated(['ID', 'Ear Type'], keep=False).sum()))
report("ID maps to >1 Noah patient no",
       int((df.groupby('ID')['Noah patient no'].nunique() > 1).sum()))
report("Noah patient no maps to >1 ID",
       int((df.groupby('Noah patient no')['ID'].nunique() > 1).sum()))
n = (df.ID < 1_000_000).sum()
report("ID is a Noah number (registration ID missing)", int(n),
       "ID equals Noah patient no; grouping still valid if one person = one ID")

# Possible same person under two IDs: identical non-placeholder DOB + sex,
# same ear, audiograms within 10 dB mean absolute difference.
cand = df[~df.DOB.str.startswith("01-Jan")]
pairs = []
for (dob, sex, ear), g in cand.groupby(["DOB", "Sex", "Ear Type"]):
    if g.ID.nunique() > 1:
        a = g[AG].to_numpy()
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                mad = np.abs(a[i] - a[j]).mean()
                if mad <= 10:
                    pairs.append({"ID_a": g.ID.iloc[i], "ID_b": g.ID.iloc[j], "DOB": dob,
                                  "Sex": sex, "Ear": ear, "audiogram_MAD_dB": round(mad, 1),
                                  "date_a": g["Last Update"].iloc[i], "date_b": g["Last Update"].iloc[j]})
possible_dups = pd.DataFrame(pairs)
report("Possible same patient under two IDs (DOB+sex+ear, audiogram MAD <=10 dB)",
       len(possible_dups), "verify by name in Noah; if same person, merge IDs for grouping")

# ----------------------------------------------------------------------------
# 2. Dates, age, audiogram-to-fitting gap
# ----------------------------------------------------------------------------
print("\n2. DATES AND AGE")
for c in ["DOB", "Last Update", "Audiogram date"]:
    df[c + "_dt"] = pd.to_datetime(df[c], format="%d-%b-%Y", errors="coerce")
    report(f"Unparseable {c}", int(df[c + "_dt"].isna().sum()))
print(f"  fitting dates  : {df['Last Update_dt'].min().date()} to {df['Last Update_dt'].max().date()}")
print(f"  audiogram dates: {df['Audiogram date_dt'].min().date()} to {df['Audiogram date_dt'].max().date()}")

age_chk = ((df["Last Update_dt"] - df["DOB_dt"]).dt.days / 365.25).astype(int)
report("Age column disagrees with DOB -> fitting date", int((age_chk != df.Age).sum()))
report("Age < 18", int((df.Age < 18).sum()))

gap = (df["Last Update_dt"] - df["Audiogram date_dt"]).dt.days
report("Gap column disagrees with dates", int((gap != df["Days audiogram to fitting"]).sum()))
report("Audiogram after fitting (negative gap)", int((gap < 0).sum()))
print("  gap distribution (days):",
      pd.cut(gap, [-1, 0, 30, 90, 180, 365, 10_000],
             labels=["0", "1-30", "31-90", "91-180", "181-365", ">365"]).value_counts().sort_index().to_dict())
m = gap > MAX_GAP_DAYS
report(f"Gap > {MAX_GAP_DAYS} days (excluded from main cohort)",
       flag(m, f"gap>{MAX_GAP_DAYS}d", ["Days audiogram to fitting"]))
df["include_main"] = ~m

m = df.Note.fillna("").str.contains("Sex not set")
report("Sex not set in Noah but Sex column filled", flag(m, "sex source unclear", ["Sex"]),
       "confirm where Sex came from")

# ----------------------------------------------------------------------------
# 3. Audiogram (dB HL)
# ----------------------------------------------------------------------------
print("\n3. AUDIOGRAM")
print(df[AG].agg(["min", "max", "mean"]).round(1).to_string())
report("Thresholds not a multiple of 5 dB", int((df[AG] % 5 != 0).any(axis=1).sum()))

# No-response (NR) frequencies: the threshold column holds the audiometer
# limit, not a real threshold -> right-censored value.
nr_map = {"250": "AudioGram 250", "500": "AudioGram 500", "1000": "AudioGram 1K",
          "2000": "AudioGram 2K", "4000": "AudioGram 4K", "8000": "AudioGram 8K"}
nr_lists = df["AC No Response freqs"].fillna("").str.split(",")
for f, col in nr_map.items():
    df[f"AC_NR_{f}"] = nr_lists.apply(lambda L: f in L)
m = df[[f"AC_NR_{f}" for f in nr_map]].any(axis=1)
report("Ears with >=1 AC no-response frequency (censored threshold)",
       flag(m, "AC no-response", ["AC No Response freqs"]))

# PTA definition check
pta3 = df[["AudioGram 500", "AudioGram 1K", "AudioGram 2K"]].mean(axis=1)
report("PTA Score != round(mean of 0.5/1/2 kHz)", int((pta3.round() != df["PTA Score"]).sum()),
       "PTA is the 3-frequency average")

# Clark (1981) severity on 3-frequency PTA
bins = [-11, 15, 25, 40, 55, 70, 90, 200]
labs = ["Normal", "Slight", "Mild", "Moderate", "Moderately severe", "Severe", "Profound"]
df["clark_grade"] = pd.cut(df["PTA Score"], bins, labels=labs)

# ----------------------------------------------------------------------------
# 4. Bone conduction, ABG, loss type
# ----------------------------------------------------------------------------
print("\n4. BONE CONDUCTION AND LOSS TYPE")
bc = df["BC 500/1k/2k/4k"].fillna("").str.split(" / ", expand=True)
for i, c in enumerate(["BC_500", "BC_1K", "BC_2K", "BC_4K"]):
    df[c] = pd.to_numeric(bc[i], errors="coerce")          # '—' -> NaN
gaps = pd.concat([df["AudioGram 500"] - df.BC_500,
                  df["AudioGram 1K"] - df.BC_1K,
                  df["AudioGram 2K"] - df.BC_2K], axis=1)
m = (gaps < 0).any(axis=1)
report("BC worse than AC at 0.5-2 kHz (negative ABG)",
       flag(m, "negative ABG", ["BC 500/1k/2k/4k"]), "physiologically implausible beyond test error")

print(df["Hearing loss type"].value_counts().to_string())
cond = df["Hearing loss type"].str.startswith("Conductive")
bc_normal = df[["BC_500", "BC_1K", "BC_2K"]].max(axis=1) <= 25
report("'Conductive component' ears with BC <= 25 dB HL (true conductive)",
       int((cond & bc_normal).sum()), f"of {int(cond.sum())}; the rest are mixed losses clinically")

# ----------------------------------------------------------------------------
# 5. Gains (dB) and audiologist adjustment
# ----------------------------------------------------------------------------
print("\n5. GAINS")
A, D = df[AUD].to_numpy(), df[DEF].to_numpy()
R = A - D                                                   # adjustment, dB
report("Missing audiologist gain", int(df[AUD].isna().any(axis=1).sum()))
report("Missing NAL-NL2 default gain", int(df[DEF].isna().any(axis=1).sum()))
report("Ears with any negative audiologist gain", int((A < 0).any(axis=1).sum()))
report("Ears where audiologist accepted the default exactly (all 18 deltas = 0)",
       int((R == 0).all(axis=1).sum()))
for name, M in [("audiologist", A), ("default", D)]:
    viol = (M[:, 0:6] < M[:, 6:12]).any(axis=1) | (M[:, 6:12] < M[:, 12:18]).any(axis=1)
    report(f"{name}: gain rises with input level in some band (G50<G65 or G65<G80)",
           int(viol.sum()), "diagnostic only")
m = np.abs(R).max(axis=1) > 30
df["max_abs_adjust_dB"] = np.abs(R).max(axis=1)
report("Adjustment > 30 dB in any band", flag(pd.Series(m, index=df.index),
       "adjustment >30 dB", ["HANSATON model", "max_abs_adjust_dB"]), "plausible but worth a glance")

adj = pd.DataFrame({"mean_adjust_dB": R.mean(0), "sd_dB": R.std(0),
                    "share_unchanged": (R == 0).mean(0)}, index=AUD).round(2)
print(adj.to_string())

mm = df.include_main.to_numpy()
print(f"\n  NAL-NL2 baseline MAE (predicting zero adjustment), main cohort: "
      f"{np.abs(R[mm]).mean():.2f} dB")

# ----------------------------------------------------------------------------
# 6. Device / software
# ----------------------------------------------------------------------------
print("\n6. DEVICE AND SOFTWARE")
mdl = df["HANSATON model"]
df["device_family"] = np.select([mdl.str.contains("UP"), mdl.str.contains("-R")],
                                ["BTE power (UP)", "RIC"], "Other (CIC/ITE/other)")
df["mychoice"] = mdl.str.contains("myChoice")
df["mean_adjust_dB"] = R.mean(1)
print(df.groupby("device_family")["mean_adjust_dB"].agg(["count", "mean"]).round(2).to_string())
print(pd.crosstab(df["Last Update_dt"].dt.year, df["scout version"]).to_string())
report("'Other ear already in FARE' column entirely empty",
       int(df["Other ear already in FARE"].isna().all()), "drop column")

# ----------------------------------------------------------------------------
# 7. Cohort flow (TRIPOD-AI)
# ----------------------------------------------------------------------------
main = df[df.include_main]
flow = pd.DataFrame([
    {"step": "Ears in file", "ears": len(df), "patients": df.ID.nunique()},
    {"step": f"Excluded: audiogram > {MAX_GAP_DAYS} days before fitting",
     "ears": int((~df.include_main).sum()), "patients": df[~df.include_main].ID.nunique()},
    {"step": "Main analysis cohort", "ears": len(main), "patients": main.ID.nunique()},
])
print("\n7. COHORT FLOW"); print(flow.to_string(index=False))
print("  main cohort ears per patient:", main.groupby("ID").size().value_counts().to_dict())
print("  main cohort Clark grades:", main.clark_grade.value_counts().sort_index().to_dict())

# ----------------------------------------------------------------------------
# Save
# ----------------------------------------------------------------------------
out = df.drop(columns=["Other ear already in FARE", "DOB_dt", "Audiogram date_dt"]) \
        .rename(columns={"Last Update_dt": "fitting_date"})
out.to_csv("audit_clean.csv", index=False)

flagged = pd.concat(flags, ignore_index=True)
with pd.ExcelWriter("audit_flags.xlsx") as xw:
    flow.to_excel(xw, sheet_name="Cohort flow", index=False)
    pd.DataFrame(summary).to_excel(xw, sheet_name="Check summary", index=False)
    flagged.to_excel(xw, sheet_name="Flagged records", index=False)
    possible_dups.to_excel(xw, sheet_name="Possible duplicate patients", index=False)
    adj.to_excel(xw, sheet_name="Adjustment by band")
print("\nSaved audit_clean.csv and audit_flags.xlsx")
