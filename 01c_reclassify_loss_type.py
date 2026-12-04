# =============================================================================
# Stage 1c — Clinical re-classification of hearing-loss type
# Agreed with Shaji (27 Nov 2026): replace the ABG-pattern categories with the
# conventional clinical classes using bone conduction (BC) at 0.5/1/2 kHz.
#
# Rule (frequencies 0.5, 1, 2 kHz; thresholds in dB HL):
#   * BC usable at a frequency  = BC value recorded (not '—').
#     A BC "No Response" value is the audiometer limit, so it is used only to
#     show BC is elevated; it is NOT used to compute an air-bone gap (ABG).
#   * Fewer than 2 of the 3 frequencies with BC recorded -> "BC not available"
#   * Max ABG (AC - BC, measured BC only) <= 10 dB      -> Sensorineural
#   * Max ABG > 10 dB and all recorded BC <= 25 dB HL   -> Conductive
#   * Max ABG > 10 dB and any recorded BC > 25 dB HL    -> Mixed
# The 10 dB ABG and 25 dB HL normal-BC cut-offs must be referenced to a
# verified source in the thesis before use.
#
# Input/Output: audit_clean_dedup.csv (adds columns; original column untouched)
# =============================================================================
import numpy as np
import pandas as pd

df = pd.read_csv("audit_clean_dedup.csv")

FREQS = [("500", "AudioGram 500", "BC_500"),
         ("1000", "AudioGram 1K", "BC_1K"),
         ("2000", "AudioGram 2K", "BC_2K")]
bc_nr = df["BC No Response freqs"].fillna("").astype(str).str.split(",")

abg_cols, bc_cols = [], []
for f, ac, bc in FREQS:
    is_nr = bc_nr.apply(lambda L: f in L)
    # ABG only where BC is a real (responding) threshold
    df[f"ABG_{f}"] = np.where(df[bc].notna() & ~is_nr, df[ac] - df[bc], np.nan)
    abg_cols.append(f"ABG_{f}")
    bc_cols.append(bc)

n_bc = df[bc_cols].notna().sum(axis=1)
abg_max = df[abg_cols].max(axis=1)              # NaN if no measured BC
bc_max = df[bc_cols].max(axis=1)

df["abg_max_dB"] = abg_max
df["loss_type_clinical"] = np.select(
    [(n_bc < 2) | abg_max.isna(),
     abg_max <= 10,
     (abg_max > 10) & (bc_max <= 25),
     (abg_max > 10) & (bc_max > 25)],
    ["BC not available", "Sensorineural", "Conductive", "Mixed"],
    default="BC not available")

print(pd.crosstab(df["Hearing loss type"], df["loss_type_clinical"], margins=True).to_string())
main = df[df.include_main]
print("\nMain cohort:", main["loss_type_clinical"].value_counts().to_dict())
print("Partial BC (2 of 3 freqs) classified:",
      df.loc[n_bc == 2, ["ID", "Ear Type", "loss_type_clinical"]].values.tolist())

df.to_csv("audit_clean_dedup.csv", index=False)
print("Saved audit_clean_dedup.csv with abg_max_dB and loss_type_clinical")
