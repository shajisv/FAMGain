# =============================================================================
# Stage 3 — FEATURE ENGINEERING
# Input : audit_clean_dedup.csv
# Output: stage3/features.csv            one row per ear: ID, fold, flags, X, targets
#         stage3/feature_dictionary.xlsx definition, unit, source, missing count
#
# Design rules
#   * Only per-ear deterministic transforms here. Nothing is fitted on the data
#     (no scaling, no imputation, no encoding learned from the cohort): those are
#     fitted inside each training fold in Stage 4, so no information crosses folds.
#   * No feature derived from audiologist-set gain (leakage). Checked by assertion.
#   * ID is kept only for grouping; dates, Noah no, scout version and gap days
#     are not features (scout version tracks calendar time -> poor transport).
#   * Missing bone conduction is NOT imputed here: ABG stays NaN with a
#     bc_missing flag; the Stage 4 pipeline handles it inside the fold.
#   * Folds: 5-fold StratifiedGroupKFold on the main cohort, grouped by patient
#     (both ears in the same fold), stratified by Clark grade, seed 42.
# =============================================================================
import os, sys, platform, random
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
random.seed(SEED); np.random.seed(SEED)
print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scikit-learn", sklearn.__version__, "|", platform.platform())

OUT = "stage3"; os.makedirs(OUT, exist_ok=True)
df = pd.read_csv("audit_clean_dedup.csv")

FREQ = ["250", "500", "1K", "2K", "4K", "8K"]
FREQ_HZ = ["250", "500", "1000", "2000", "4000", "8000"]
LEVELS, BANDS = ["50", "65", "80"], ["310", "850", "1.5K", "2.5K", "3.6K", "6.7K"]
AUD = [f"Gain{l}_{b}" for l in LEVELS for b in BANDS]
DEF = [c + "D" for c in AUD]

X = pd.DataFrame(index=df.index)
dic = []
def add(name, values, definition, unit, source, kind):
    X[name] = values
    dic.append({"feature": name, "definition": definition, "unit": unit,
                "source": source, "type": kind})

# --- 1. Audiogram -------------------------------------------------------------
for f, hz in zip(FREQ, FREQ_HZ):
    add(f"ac_{hz}", df[f"AudioGram {f}"],
        f"Air-conduction threshold at {hz} Hz (audiometer limit if no response)",
        "dB HL", "AudioGram " + f, "numeric")
for hz in FREQ_HZ:
    add(f"ac_nr_{hz}", df[f"AC_NR_{hz}"].astype(int),
        f"No response at {hz} Hz (threshold is a lower bound)", "0/1", "AC No Response freqs", "binary")

ac = df[[f"AudioGram {f}" for f in FREQ]].to_numpy(float)
lf = ac[:, 0:3].mean(1); hf = ac[:, 3:6].mean(1)
add("pta_3f", ac[:, 1:4].mean(1), "Mean of 500, 1000, 2000 Hz thresholds", "dB HL", "derived", "numeric")
add("pta_hf", ac[:, 3:5].mean(1), "Mean of 2000 and 4000 Hz thresholds", "dB HL", "derived", "numeric")
add("slope_hf_minus_lf", hf - lf, "Mean(2k,4k,8k) minus mean(250,500,1k): + = sloping loss",
    "dB", "derived", "numeric")
add("max_octave_step", np.max(np.diff(ac, axis=1), axis=1),
    "Largest threshold increase between adjacent octaves (steepness)", "dB", "derived", "numeric")

# --- 2. Bone conduction / loss type -------------------------------------------
add("abg_max", df["abg_max_dB"].where(df.loss_type_clinical != "BC not available"),
    "Max air-bone gap at 0.5/1/2 kHz from measured BC (NaN if BC not available)",
    "dB", "Stage 1c", "numeric (NaN allowed)")
add("bc_missing", (df.loss_type_clinical == "BC not available").astype(int),
    "Bone conduction not available (< 2 of 0.5/1/2 kHz recorded)", "0/1", "Stage 1c", "binary")
add("conductive_component", df.loss_type_clinical.isin(["Mixed", "Conductive"]).astype(int),
    "Conductive component present (clinical Mixed or Conductive; merged because Conductive n = 13)",
    "0/1", "Stage 1c", "binary")

# --- 3. Patient and device ----------------------------------------------------
add("age", df.Age, "Age at fitting", "years", "Age", "numeric")
add("female", (df.Sex == "Female").astype(int), "Sex female", "0/1", "Sex", "binary")
add("right_ear", (df["Ear Type"] == "Right").astype(int), "Right ear", "0/1", "Ear Type", "binary")
bil = df.groupby("ID")["Ear Type"].transform("nunique").eq(2)
add("bilateral_fit", bil.astype(int), "Patient fitted in both ears", "0/1", "derived from ID", "binary")
add("dev_bte_power", (df.device_family == "BTE power (UP)").astype(int),
    "BTE power device (model name contains 'UP')", "0/1", "HANSATON model", "binary")
add("dev_other", (df.device_family == "Other (CIC/ITE/other)").astype(int),
    "CIC / ITE / other style (reference category = RIC)", "0/1", "HANSATON model", "binary")
m = df["HANSATON model"]
add("line_beat", m.str.contains(r"\bbeat\b").astype(int), "Product line 'beat'", "0/1", "HANSATON model", "binary")
add("mychoice", df.mychoice.astype(int), "myChoice variant", "0/1", "HANSATON model", "binary")
add("prior_ha_use", df["Previous Fitting"].map({"Yes": 1, "No": 0}),
    "Fitted with another hearing aid before the final device (NaN if not recorded)",
    "0/1", "Previous Fitting (added 27 Nov 2026)", "binary (NaN allowed)")

# --- 4. NAL-NL2 default gains (software prescription, input) ------------------
for c in DEF:
    l, b = c[4:6], c[7:-1]
    add(f"nal_{l}_{b}", df[c], f"NAL-NL2 default gain, input {l} dB SPL, band {b}Hz",
        "dB", c, "numeric")

# --- Targets -----------------------------------------------------------------
Y_RES = pd.DataFrame({f"adj_{c[4:6]}_{c[7:]}": df[c] - df[c + "D"] for c in AUD})   # residual
Y_DIR = pd.DataFrame({f"aud_{c[4:6]}_{c[7:]}": df[c] for c in AUD})                  # direct

# --- Leakage guard -------------------------------------------------------------
forbidden = set(AUD) | {"mean_adjust_dB", "max_abs_adjust_dB", "Hearing loss type"}
assert not forbidden & set(X.columns), "leakage: forbidden column in features"
assert not any(c.startswith(("adj_", "aud_")) for c in X.columns)
for c in X.columns:                       # no feature may be (near-)identical to a target
    if X[c].dtype.kind in "if" and X[c].notna().all():
        r = Y_RES.corrwith(X[c]).abs().max()
        assert r < 0.95, f"{c} nearly identical to a residual target (|r|={r:.2f})"

# --- Folds (main cohort only) -----------------------------------------------------
fold = pd.Series(-1, index=df.index)
main = df.include_main.to_numpy()
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
mi = np.where(main)[0]
for k, (_, te) in enumerate(sgkf.split(mi, df.clark_grade.iloc[mi].astype(str), df.ID.iloc[mi])):
    fold.iloc[mi[te]] = k
assert df.loc[main].groupby("ID").apply(lambda g: fold[g.index].nunique()).max() == 1, "patient split across folds"

out = pd.concat([df[["ID"]], fold.rename("fold"), df[["include_main", "clark_grade"]], X, Y_RES, Y_DIR], axis=1)
out.to_csv(f"{OUT}/features.csv", index=False)

# --- Dictionary and checks ----------------------------------------------------------
d = pd.DataFrame(dic)
d["missing_main"] = [int(X.loc[main, c].isna().sum()) for c in d.feature]
d["positive_main (binary)"] = [int(X.loc[main, c].sum()) if t.startswith("binary") else "" for c, t in zip(d.feature, d.type)]
tg = pd.DataFrame({"target": list(Y_RES.columns) + list(Y_DIR.columns),
                   "definition": ["Audiologist-set minus NAL-NL2 default gain (residual formulation)"] * 18
                                 + ["Audiologist-set gain (direct formulation)"] * 18, "unit": "dB"})
fs = out[main].groupby("fold").agg(ears=("ID", "size"), patients=("ID", "nunique"))
fs["clark_severe_or_profound"] = out[main].groupby("fold").clark_grade.apply(lambda s: s.isin(["Severe", "Profound"]).sum())
fs["bte_power"] = out[main].groupby("fold").dev_bte_power.sum()
fs["mean_adj_dB"] = Y_RES[main].mean(1).groupby(out.fold[main]).mean().round(2)

num = [c for c in X.columns if X[c].dtype.kind in "if" and not c.startswith("nal_")]
cm = X.loc[main, num].corr(method="spearman").abs()
pairs = [(a, b, round(cm.loc[a, b], 2)) for i, a in enumerate(num) for b in num[i+1:] if cm.loc[a, b] >= 0.85]
hi = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "|spearman|"])

with pd.ExcelWriter(f"{OUT}/feature_dictionary.xlsx") as xw:
    d.to_excel(xw, sheet_name="Features", index=False)
    tg.to_excel(xw, sheet_name="Targets", index=False)
    fs.to_excel(xw, sheet_name="Fold balance")
    hi.to_excel(xw, sheet_name="Highly correlated pairs", index=False)
    pd.DataFrame({"excluded column": ["ID", "DOB", "Last Update / fitting_date", "Audiogram date",
                  "Days audiogram to fitting", "Noah patient no", "scout version", "Note",
                  "PTA Score", "Hearing loss type (old ABG-pattern labels)", "Audiologist gains (Gain..)",
                  "mean_adjust_dB, max_abs_adjust_dB", "BC masked at 0.5-2k"],
                  "reason": ["grouping only", "age already captures it", "time, not patient property",
                  "time", "data-quality variable, used for cohort selection", "identifier",
                  "tracks calendar time; would not transport to future fittings", "free text",
                  "duplicate of pta_3f", "replaced by clinical classification", "targets (leakage)",
                  "computed from targets (leakage)", "test procedure detail; reconsider if examiner asks"]}
                 ).to_excel(xw, sheet_name="Excluded columns", index=False)

print(f"\nFeatures: {X.shape[1]}  (non-NAL: {X.shape[1]-18}, NAL-NL2 defaults: 18)")
print(f"Targets : 18 residual + 18 direct")
print(f"Main cohort {main.sum()} ears; sensitivity-only {(~main).sum()} ears (fold = -1)")
print(fs.to_string()); print(hi.to_string(index=False))
print(d[d.missing_main > 0][["feature", "missing_main"]].to_string(index=False))
print(f"Saved {OUT}/features.csv and {OUT}/feature_dictionary.xlsx")
