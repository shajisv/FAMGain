# =============================================================================
# Stage 1b — Remove duplicate patients (same person registered under two IDs)
# Rule agreed with Shaji (27 Nov 2026): keep the record with the LATEST fitting
# date, drop the older one. Where both ears of the older ID duplicate the newer
# ID, both ears are dropped so the person appears under one ID only.
# Exception (agreed same day): for DOB 01-Mar-1950 the later fitting used a
# 406-day-old audiogram, so the record with the same-day audiogram is kept.
# Input : audit_clean.csv   Output: audit_clean_dedup.csv
# =============================================================================
import pandas as pd

df = pd.read_csv("audit_clean.csv")
n0, p0 = len(df), df.ID.nunique()

# (ID kept, ID dropped, ears dropped) — confirmed duplicates from audit_flags.xlsx
DUPLICATES = [
    (20022033, 20018190, ["Left", "Right"]),  # DOB 01-Mar-1950 M; keep 11-Apr-2026 (same-day audiogram),
                                              # drop 27-Apr-2026 (audiogram 406 days old)
    (3257,     4762,     ["Left"]),           # DOB 10-Feb-1951 F; 24-Jan-2025 vs 20-Jun-2024
    (20019530, 20015194, ["Right"]),          # DOB 14-Jul-1961 M; 19-Sep-2025 vs 06-Jun-2024
    (20003922, 20016967, ["Right"]),          # DOB 15-Jun-1949 M; 14-Jul-2025 vs 09-Jan-2025
]

drop = pd.Series(False, index=df.index)
LATEST_RULE_EXCEPTIONS = {20022033}
for keep_id, drop_id, ears in DUPLICATES:
    d_keep = pd.to_datetime(df.loc[df.ID == keep_id, "Last Update"], format="%d-%b-%Y").max()
    d_drop = pd.to_datetime(df.loc[df.ID == drop_id, "Last Update"], format="%d-%b-%Y").max()
    if keep_id not in LATEST_RULE_EXCEPTIONS:
        assert d_keep > d_drop, f"{keep_id} is not the later fitting"
    m = (df.ID == drop_id) & df["Ear Type"].isin(ears)
    assert m.sum() == len(ears), f"expected {len(ears)} rows for {drop_id}"
    drop |= m

print(df.loc[drop, ["ID", "Ear Type", "Last Update", "include_main"]].to_string(index=False))
assert not df.loc[drop].ID.isin(df.loc[~drop].ID).any(), "a dropped ID still has rows left"
df = df.loc[~drop].reset_index(drop=True)

main = df[df.include_main]
print(f"\nAll ears : {n0} -> {len(df)}   patients {p0} -> {df.ID.nunique()}")
print(f"Main cohort: {len(main)} ears, {main.ID.nunique()} patients "
      f"(ears per patient {main.groupby('ID').size().value_counts().to_dict()})")
df.to_csv("audit_clean_dedup.csv", index=False)
print("Saved audit_clean_dedup.csv")
