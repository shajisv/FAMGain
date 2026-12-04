# Runs the whole analysis in order. Usage (Colab cell):  !python run_all.py
# Put this file, all numbered scripts and Final_Database_For_Analysis27.11.2026.csv
# (the repaired master file) in the same folder, and run from that folder.
import subprocess, sys, time, os

STEPS = [
    ("01_data_audit.py",                 "data audit, flags, inclusion"),
    ("01b_remove_duplicates.py",         "remove duplicate patients"),
    ("01c_reclassify_loss_type.py",      "clinical hearing-loss type"),
    ("02_descriptive.py",                "descriptive tables and figures 1-5"),
    ("03_features.py",                   "features and patient-grouped folds"),
    ("04_baselines.py",                  "NAL-NL2, mean, ridge, gradient boosting"),
    ("05_deep_models.py",                "MLP and Wide&Deep"),
    ("06_evaluation.py",                 "subgroups, calibration, sensitivity, figures 6-8"),
    ("07_sanity_checks.py",              "clinical plausibility checks"),
    ("08_interpretation.py",             "permutation importance, figures 9-10"),
    ("09_famgain_net.py",                 "FAMGain-Net and ablations"),
    ("10_two_stage_and_uncertainty.py",  "two-stage model, conformal intervals, figure 12"),
]
assert os.path.exists("Final_Database_For_Analysis27.11.2026.csv"), "master data file not found in this folder"
t0 = time.time()
for script, what in STEPS:
    print(f"\n=== {script}: {what} ===", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore", script])
    if r.returncode != 0:
        sys.exit(f"Stopped: {script} failed (exit {r.returncode}). Fix it and rerun from this step.")
    print(f"--- done in {time.time() - t:.0f} s", flush=True)
print(f"\nAll steps finished in {(time.time() - t0) / 60:.1f} min.")
