# Hearing aid gain prediction: analysis scripts

Thesis data analysis on NISH fitting records (main cohort 706 ears, 465 patients).
Final model: **FAMGain-Net** (`09_famgain_net.py`) with adaptive conformal prediction
intervals (`10_two_stage_and_uncertainty.py`).

## Quick start in Google Colab

1. Put these in one folder (Google Drive is best, so outputs survive the session):
   - all `.py` files from this zip
   - the master data file, named exactly `Final_Database_For_Analysis27.11.2026.csv`
     (use the *repaired* file `Final_Database_For_Analysis27.11.2026_repaired.csv` and rename it)
2. In Colab:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   %cd /content/drive/MyDrive/<your folder>
   !python run_all.py
   ```
   Or run the scripts one by one in the order below with `!python <script>`.
3. Total time on a Colab CPU: roughly 15–25 minutes. No GPU needed.
   pandas, numpy, scikit-learn, scipy, matplotlib, openpyxl and PyTorch are pre-installed in Colab.

## Run order

| Step | Script | What it does | Main outputs |
| --- | --- | --- | --- |
| 0 | `00_repair_excel_corruption.py` | Only needed again if the CSV is re-saved from Excel: restores the two no-response columns from the earlier version | repaired master CSV |
| 1 | `01_data_audit.py` | Types and checks every column, flags records, marks audiograms > 365 days old | `audit_clean.csv`, `audit_flags.xlsx` |
| 1b | `01b_remove_duplicates.py` | Removes 4 duplicate patient pairs (5 ears) | `audit_clean_dedup.csv` |
| 1c | `01c_reclassify_loss_type.py` | Clinical loss type from bone conduction | adds `loss_type_clinical` |
| 2 | `02_descriptive.py` | Cohort tables, figures 1–5 | `stage2/` |
| 3 | `03_features.py` | 46 features, targets, 5 patient-grouped folds | `stage3/features.csv` |
| 4 | `04_baselines.py` | NAL-NL2, mean adjustment, ridge, gradient boosting | `stage4/` |
| 5 | `05_deep_models.py` | MLP and Wide&Deep | `stage5/` |
| 6 | `06_evaluation.py` | Subgroups, failure cases, calibration, sensitivity, figures 6–8 | `stage6/` |
| 7 | `07_sanity_checks.py` | Level order, compression, negative gain | `stage7/` |
| 8 | `08_interpretation.py` | Permutation importance, ridge coefficients, figures 9–10 | `stage8/` |
| 9 | `09_famgain_net.py` | **FAMGain-Net** and two ablations | `stage9/` |
| 10 | `10_two_stage_and_uncertainty.py` | Two-stage model, conformal intervals, figure 12 | `stage10/` |
| 11 | `11_seed_robustness.py` | Neural models over 5 seeds: mean ± SD, paired differences, coverage per seed (run the seed loop below first) | `stage11/` |
| 12 | `12_colab_result_figures.py` | Summary figures A–G from the Colab run (values typed in from its log) | `figures_colab/` |
| 13 | `13_significance_tests.py` | Patient-cluster bootstrap CIs, Holm-adjusted p, Wilcoxon, equivalence (TOST), plausibility tests, by Clark grade; no re-training (needs 4, 5, 9 and the seed loop) | `stage13/` |
| 14 | `14_one_ear_per_patient.py` | Sensitivity: patient-weighted MAE, one random ear per patient (1000 draws), right/left only, bilateral vs unilateral; no re-training | `stage14/` |
| 15 | `15_sample_size.py` | Riley et al. (2019, 2020) minimum sample size for each of the 18 continuous outcomes, post-hoc; ridge effective parameters | `stage15/` |
| 16 | `16_famgain_predict.py` | Stand-alone predictor for new patients: `train` (final model on all 706 ears + 90% intervals), `template` (input CSV layout), `predict file.csv` (gains, intervals, flags) | `famgain_model/`, `*_predictions.csv` |
| 17 | `17_clinical_adjustments.py` | Paper 2: how audiologists change the NAL-NL2 starting gains (band x level, compression, mixed model, two ears, plausibility), figures 1-2; needs only 1, 1b, 1c | `stage17/` |

Dependencies: 1 → 1b → 1c → 2 and 3; 3 → 4 → 5; 6, 7 and 8 need 4 and 5;
9 needs 4 and 5 (for comparison); 10 needs 4 and 9.
To see only the final model's results: run 1, 1b, 1c, 3, 4, 5, 9, 10.

## Seed robustness (stage 11, optional, about 40–70 min on Colab CPU)

```python
!for s in 1 2 3 4; do SEED=$s python 05_deep_models.py; SEED=$s python 09_famgain_net.py; done
!python 11_seed_robustness.py
```
Seed 42 is the main run; the extra seeds write to `stage5_seedN/` and `stage9_seedN/`.

## Reproducing the reference numbers exactly

Neural results move by up to ~0.1 dB with library versions. To match the reference run,
`!pip install -q -r requirements.txt`, restart the runtime, then run as above.

## Notes

- Random seeds are fixed (42). Results may differ by about 0.01 dB from the reported values
  if Colab's library versions differ; each script prints its versions.
- `01_data_audit.py` detects no-response lists that Excel turned into numbers ("4000,8000" → "40,008,000") and decodes them back; it stops only if an entry cannot be decoded uniquely. Either the original upload or the repaired file now gives identical results.
- Never open the CSV in Excel and save it again without setting the columns
  `BC No Response freqs` and `AC No Response freqs` to Text: Excel turns "2000,4000" into a number.
- Leakage safeguards: no feature derived from audiologist gains (checked by assertion);
  both ears of a patient always in the same fold; imputation, scaling and tuning inside training folds.
- The architecture figure (`fig11_famgain_net_architecture.svg/png`) was drawn separately and is included.
