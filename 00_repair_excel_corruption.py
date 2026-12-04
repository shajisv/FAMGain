# =============================================================================
# Stage 0 — Repair Excel-save corruption in the updated database (27 Nov 2026)
# When the file was re-saved from Excel to add 'Previous Fitting', Excel read
# comma lists such as "2000,4000" as numbers and wrote "20,004,000".
# Only 'BC No Response freqs' and 'AC No Response freqs' were affected, and only
# in rows with two or more frequencies. Every other cell is unchanged, so these
# two columns are restored from the previous version (same rows, same order).
# =============================================================================
import pandas as pd

NEW = "Final_Database_For_Analysis27.11.2026_with_previous_fitting.csv"
OLD = "Final_Database_For_Analysis27.11.2026_before_previous_fitting.csv"
new, old = pd.read_csv(NEW), pd.read_csv(OLD)

assert (new[["ID", "Ear Type"]].to_numpy() == old[["ID", "Ear Type"]].to_numpy()).all(), "row order differs"
for c in old.columns:                                    # nothing else may differ
    if c not in ("BC No Response freqs", "AC No Response freqs"):
        same = (new[c] == old[c]) | (new[c].isna() & old[c].isna())
        assert same.all(), f"unexpected change in {c}"

for c in ("BC No Response freqs", "AC No Response freqs"):
    print(f"{c}: {(new[c].fillna('') != old[c].fillna('')).sum()} cells restored")
    new[c] = old[c]

new["Previous Fitting"] = new["Previous Fitting"].str.strip().replace("", pd.NA)
print("Previous Fitting:", new["Previous Fitting"].value_counts(dropna=False).to_dict())
new.to_csv("Final_Database_For_Analysis27.11.2026.csv", index=False)   # input to Stage 1
print("Saved repaired file as Final_Database_For_Analysis27.11.2026.csv")
