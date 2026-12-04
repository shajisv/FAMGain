# =============================================================================
# FAMGain-Net — stand-alone predictor for NEW patients
#
# Three commands (run from the PhDScripts folder in Colab with !python ...):
#
#   python 16_famgain_predict.py train
#       Trains the final FAMGain-Net on ALL 706 main-cohort ears
#       (stage3/features.csv), with the same protocol as stage 9: small grid,
#       inner patient-grouped 20% validation with early stopping, refit at
#       1.25x epochs, 5-seed ensemble. Also fits the 90% prediction intervals
#       from the out-of-fold residuals of stage 9 (all seed runs found).
#       Saves everything in famgain_model/famgain_model.pt (about 5 minutes on CPU).
#
#   python 16_famgain_predict.py template
#       Writes new_patients_template.csv: the input columns with one example
#       row (a synthetic "median" ear built from cohort medians, not a real patient).
#
#   python 16_famgain_predict.py predict new_patients.csv
#       Reads one row per ear, builds the 46 model features exactly as in
#       stage 3, and writes new_patients_predictions.csv with, per band and
#       input level: the NAL-NL2 starting gain, the predicted audiologist gain
#       (rounded to 1 dB), its 90% interval and the change from NAL-NL2.
#       It also prints a readable table per ear.
#
# IMPORTANT
#   * The model predicts the audiologist's ADJUSTMENT to the software's
#     NAL-NL2 starting gains, so the 18 NAL-NL2 default gains from HANSATON
#     Scout (with acclimatization as in the clinic) are REQUIRED inputs, as
#     well as the audiogram.
#   * Research tool, not a clinical device. Trained on adults (>= 18 years),
#     one centre, HANSATON devices, audiograms <= 365 days old. Outputs are a
#     suggested starting point for the audiologist, never a final fitting.
#   * Level order (G50 >= G65 >= G80) is guaranteed by construction; negative
#     gain is not, and is flagged.
# =============================================================================
import os, sys, platform, random, itertools, re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
OUT_DIR = "famgain_model"; BUNDLE = os.path.join(OUT_DIR, "famgain_model.pt")
AFH = ["250", "500", "1000", "2000", "4000", "8000"]
LEVELS, BANDS = ["50", "65", "80"], ["310", "850", "1.5K", "2.5K", "3.6K", "6.7K"]
NAL_COLS = [f"nal_{l}_{b}" for l in LEVELS for b in BANDS]                     # model order: level-major
FEAT = ([f"ac_{h}" for h in AFH] + [f"ac_nr_{h}" for h in AFH] +
        ["pta_3f", "pta_hf", "slope_hf_minus_lf", "max_octave_step", "abg_max", "bc_missing",
         "conductive_component", "age", "female", "right_ear", "bilateral_fit", "dev_bte_power",
         "dev_other", "line_beat", "mychoice", "prior_ha_use"] + NAL_COLS)
AF = np.array([250, 500, 1000, 2000, 4000, 8000.]); BF = np.array([310, 850, 1500, 2500, 3600, 6700.])

# Input columns of the new-patient CSV (one row per ear)
IN_COLS = (["patient_id", "ear", "age", "sex", "bilateral_fit", "device_model", "prior_ha_use"] +
           [f"AC_{h}" for h in AFH] + ["AC_no_response"] +
           ["BC_500", "BC_1000", "BC_2000", "BC_no_response"] +
           [f"NAL{l}_{b}" for l in LEVELS for b in BANDS])

def set_seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)

# ----------------------------------------------------------------------------- model (as stage 9)
def isp(x): return x + torch.log(-torch.expm1(-x))

class FAMGain(nn.Module):
    def __init__(self, p, h, dr, nbf=11, ctx=16, emb=6):
        super().__init__()
        self.ctx = nn.Sequential(nn.Linear(p, h), nn.ReLU(), nn.Dropout(dr), nn.Linear(h, ctx), nn.ReLU())
        self.emb = nn.Embedding(6, emb)
        self.head = nn.Sequential(nn.Linear(nbf + ctx + emb, h), nn.ReLU(), nn.Dropout(dr),
                                  nn.Linear(h, h), nn.ReLU(), nn.Dropout(dr), nn.Linear(h, 3))
        self.wide = nn.Linear(p, 6)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, xg, xb, nal):
        n = xg.shape[0]; c = self.ctx(xg)
        e = self.emb.weight.unsqueeze(0).expand(n, -1, -1)
        z = self.head(torch.cat([xb, c.unsqueeze(1).expand(-1, 6, -1), e], dim=2))
        a = z[..., 0] + self.wide(xg)
        n50, n65, n80 = nal[:, 0:6], nal[:, 6:12], nal[:, 12:18]
        g65 = n65 + a
        g50 = g65 + F.softplus(isp((n50 - n65).clamp(min=0.5)) + z[..., 1])
        g80 = g65 - F.softplus(isp((n65 - n80).clamp(min=0.5)) + z[..., 2])
        return torch.cat([g50, g65, g80], 1)

def band_features(AC, NRF, NAL):
    """Ears x 6 bands x 11 band-local features (identical to stage 9)."""
    la, lb = np.log2(AF), np.log2(BF); out = []
    for j, f in enumerate(lb):
        i = int(np.clip(np.searchsorted(la, f) - 1, 0, 4)); w = (f - la[i]) / (la[i + 1] - la[i])
        nal = NAL[:, [j, 6 + j, 12 + j]]
        out.append(np.column_stack([(1 - w) * AC[:, i] + w * AC[:, i + 1], AC[:, i], AC[:, i + 1],
                                    AC[:, i + 1] - AC[:, i], NRF[:, i], NRF[:, i + 1],
                                    nal, nal[:, 0] - nal[:, 1], nal[:, 1] - nal[:, 2]]))
    return np.stack(out, axis=1).astype(float)

def train_net(data, cfg, seed, va=None, epochs=None, max_epochs=2000, patience=120):
    set_seed(seed)
    xg, xb, nal, y = [torch.tensor(a, dtype=torch.float32) for a in data]
    net = FAMGain(xg.shape[1], cfg["hidden"], cfg["dropout"])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=cfg["wd"]); lf = nn.L1Loss()
    if va is not None:
        vg, vb, vn, vy = [torch.tensor(a, dtype=torch.float32) for a in va]
        best, best_ep, wait = np.inf, 0, 0
        for ep in range(1, max_epochs + 1):
            net.train(); opt.zero_grad(); lf(net(xg, xb, nal), y).backward(); opt.step()
            net.eval()
            with torch.no_grad(): v = lf(net(vg, vb, vn), vy).item()
            if v < best - 1e-4: best, best_ep, wait = v, ep, 0
            else:
                wait += 1
                if wait > patience: break
        return best, best_ep
    for _ in range(epochs):
        net.train(); opt.zero_grad(); lf(net(xg, xb, nal), y).backward(); opt.step()
    net.eval(); return net

# ----------------------------------------------------------------------------- new-patient features
VALID_FREQ = {"125", "250", "500", "750", "1000", "1500", "2000", "3000", "4000", "6000", "8000", "12000"}

def _flags(val, freqs):
    """'4000,8000' -> set of frequencies; also accepts '4k 8k', blanks."""
    s = "" if pd.isna(val) else str(val)
    found = set()
    for tok in re.split(r"[,\s;/]+", s.strip()):
        if not tok: continue
        t = tok.lower().replace("hz", "")
        if t.endswith("k"): t = str(int(float(t[:-1]) * 1000))
        try: t = str(int(float(t)))
        except ValueError: raise SystemExit(f"STOP: cannot read no-response frequency '{tok}'")
        if t not in VALID_FREQ: raise SystemExit(f"STOP: '{tok}' is not an audiometric frequency")
        if t in freqs: found.add(t)                      # other frequencies (e.g. 6000) are not model inputs
    return found

def _yes(v):
    s = str(v).strip().lower()
    if s in ("yes", "y", "1", "true"): return 1.0
    if s in ("no", "n", "0", "false"): return 0.0
    return np.nan

def build_features(raw):
    """Raw new-patient table -> (46-feature DataFrame, warnings list). Same rules as stages 1, 1c and 3."""
    miss = [c for c in IN_COLS if c not in raw.columns]
    if miss: raise SystemExit(f"STOP: input is missing columns {miss}. Run the 'template' command for the layout.")
    X, warn = pd.DataFrame(index=raw.index), []
    AC = raw[[f"AC_{h}" for h in AFH]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if np.isnan(AC).any(): raise SystemExit("STOP: every AC threshold (250-8000 Hz) is required")
    for k, h in enumerate(AFH): X[f"ac_{h}"] = AC[:, k]
    nr = raw["AC_no_response"].map(lambda v: _flags(v, AFH))
    for h in AFH: X[f"ac_nr_{h}"] = nr.map(lambda S: float(h in S))
    X["pta_3f"] = AC[:, 1:4].mean(1); X["pta_hf"] = AC[:, 3:5].mean(1)
    X["slope_hf_minus_lf"] = AC[:, 3:6].mean(1) - AC[:, 0:3].mean(1)
    X["max_octave_step"] = np.max(np.diff(AC, axis=1), axis=1)
    # bone conduction -> ABG and clinical loss type (stage 1c rule)
    bc_nr = raw["BC_no_response"].map(lambda v: _flags(v, ["500", "1000", "2000"]))
    BC = raw[["BC_500", "BC_1000", "BC_2000"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    abg = np.full(BC.shape, np.nan)
    for k, f in enumerate(["500", "1000", "2000"]):
        ok = ~np.isnan(BC[:, k]) & ~bc_nr.map(lambda S: f in S).to_numpy()
        abg[ok, k] = AC[ok, k + 1] - BC[ok, k]
    n_bc = (~np.isnan(BC)).sum(1)
    with np.errstate(all="ignore"):
        abg_max = np.nanmax(np.where(np.isnan(abg), -np.inf, abg), axis=1)
    abg_max[np.isinf(abg_max)] = np.nan
    bc_max = np.nanmax(np.where(np.isnan(BC), -np.inf, BC), axis=1)
    not_avail = (n_bc < 2) | np.isnan(abg_max)
    conductive = ~not_avail & (abg_max > 10)                       # Mixed or Conductive
    X["abg_max"] = np.where(not_avail, np.nan, abg_max)
    X["bc_missing"] = not_avail.astype(float)
    X["conductive_component"] = conductive.astype(float)
    # patient and device
    X["age"] = pd.to_numeric(raw["age"], errors="coerce")
    sex = raw["sex"].astype(str).str.strip().str.lower()
    if not sex.isin(["male", "female", "m", "f"]).all(): raise SystemExit("STOP: sex must be Male or Female")
    X["female"] = sex.isin(["female", "f"]).astype(float)
    ear = raw["ear"].astype(str).str.strip().str.lower()
    if not ear.isin(["right", "left", "r", "l"]).all(): raise SystemExit("STOP: ear must be Right or Left")
    X["right_ear"] = ear.isin(["right", "r"]).astype(float)
    X["bilateral_fit"] = raw["bilateral_fit"].map(_yes)
    if X["bilateral_fit"].isna().any(): raise SystemExit("STOP: bilateral_fit must be Yes or No")
    mdl = raw["device_model"].fillna("").astype(str)
    X["dev_bte_power"] = mdl.str.contains("UP").astype(float)
    X["dev_other"] = (~mdl.str.contains("UP") & ~mdl.str.contains("-R")).astype(float)
    X["line_beat"] = mdl.str.contains(r"\bbeat\b").astype(float)
    X["mychoice"] = mdl.str.contains("myChoice").astype(float)
    X["prior_ha_use"] = raw["prior_ha_use"].map(_yes)                  # blank -> imputed like training
    NAL = raw[[f"NAL{l}_{b}" for l in LEVELS for b in BANDS]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if np.isnan(NAL).any(): raise SystemExit("STOP: all 18 NAL-NL2 default gains from Scout are required")
    for k, c in enumerate(NAL_COLS): X[c] = NAL[:, k]
    # range checks (warnings, not errors)
    for i, r in raw.iterrows():
        tag = f"{r['patient_id']} {r['ear']}"
        if X.at[i, "age"] < 18 or np.isnan(X.at[i, "age"]): warn.append(f"{tag}: age outside training range (adults only)")
        if (AC[i] < -10).any() or (AC[i] > 120).any(): warn.append(f"{tag}: AC threshold outside -10 to 120 dB HL")
        if (AC[i] % 5 != 0).any(): warn.append(f"{tag}: AC thresholds are usually multiples of 5 dB")
        n = NAL[i].reshape(3, 6)
        if ((n[0] < n[1]) | (n[1] < n[2])).any(): warn.append(f"{tag}: NAL-NL2 gains rise with input level in some band; check entry")
        if mdl[i] == "": warn.append(f"{tag}: device_model blank, treated as 'Other' style")
    return X[FEAT], warn

# ----------------------------------------------------------------------------- TRAIN
def cmd_train():
    import sklearn
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import Ridge
    print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
          "| scikit-learn", sklearn.__version__, "| torch", torch.__version__, "|", platform.platform())
    set_seed(SEED); torch.set_num_threads(max(1, os.cpu_count() or 1))
    d = pd.read_csv("stage3/features.csv"); d = d[d.include_main].reset_index(drop=True)
    AUD = [c for c in d.columns if c.startswith("aud_")]
    assert [c for c in d.columns if c.startswith("nal_")] == NAL_COLS
    assert set(FEAT) <= set(d.columns) and len(FEAT) == 46
    Xg_raw = d[FEAT].to_numpy(float); Y = d[AUD].to_numpy(np.float32); NALv = d[NAL_COLS].to_numpy(np.float32)
    groups = d.ID.to_numpy()
    imp = SimpleImputer(strategy="median").fit(Xg_raw); sc = StandardScaler().fit(imp.transform(Xg_raw))
    Xg = sc.transform(imp.transform(Xg_raw))
    BAND = band_features(d[[f"ac_{h}" for h in AFH]].to_numpy(float), d[[f"ac_nr_{h}" for h in AFH]].to_numpy(float),
                         NALv.astype(float))
    flat = BAND.reshape(-1, BAND.shape[2]); bmu, bsd = flat.mean(0), flat.std(0) + 1e-6
    Xb = (BAND - bmu) / bsd
    print(f"training on {len(d)} ears, {d.ID.nunique()} patients")

    # hyperparameters: same grid and inner grouped 20% split as stage 9
    GRID = [dict(hidden=h, dropout=dr, wd=wd) for h, dr, wd in itertools.product([32, 64], [0.1, 0.3], [1e-4, 1e-2])]
    itr, iva = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(Xg, groups=groups))
    ALL = (Xg, Xb, NALv, Y)
    res = []
    for cfg in GRID:
        v, ep = train_net(tuple(a[itr] for a in ALL), cfg, SEED, va=tuple(a[iva] for a in ALL))
        res.append((v, ep, cfg)); print(f"  {cfg}: inner MAE {v:.3f} dB at epoch {ep}")
    v, ep, cfg = min(res, key=lambda r: r[0]); epochs = int(round(ep * 1.25))
    print(f"chosen {cfg}, refit for {epochs} epochs x 5 seeds")
    nets = [train_net(ALL, cfg, SEED + 100 * s, epochs=epochs) for s in range(5)]
    with torch.no_grad():
        fit = np.mean([n(*[torch.tensor(a, dtype=torch.float32) for a in (Xg, Xb, NALv)]).numpy() for n in nets], 0)
    print(f"apparent (training) MAE {np.abs(fit - Y).mean():.2f} dB (optimistic; cross-validated MAE is in stage 9/11)")

    # 90% intervals from OUT-OF-FOLD residuals (stage 9, all seed runs found)
    runs = [p for p in ["stage9"] + [f"stage9_seed{s}" for s in (1, 2, 3, 4)]
            if os.path.exists(f"{p}/oof_predictions_famgain.csv")]
    if not runs: raise SystemExit("STOP: run 09_famgain_net.py first (its out-of-fold predictions calibrate the intervals)")
    OOF = []
    for p in runs:
        o = pd.read_csv(f"{p}/oof_predictions_famgain.csv"); assert (o.ID.to_numpy() == groups).all()
        OOF.append(o[[f"FAMGain-Net|{c}" for c in AUD]].to_numpy())
    R = Y - np.mean(OOF, 0); ear_abs = np.abs(R).mean(1)
    dm = GridSearchCV(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge()),
                      {"ridge__alpha": np.logspace(-2, 3, 11)}, cv=GroupKFold(4),
                      scoring="neg_mean_absolute_error").fit(Xg_raw, np.log(ear_abs + 0.5), groups=groups)
    rp = dm.best_estimator_
    sig = np.exp(rp.predict(Xg_raw)); S = np.abs(R) / sig[:, None]; n = len(S)
    q90 = np.quantile(S, min(1.0, np.ceil((n + 1) * 0.9) / n), axis=0, method="higher")
    cov = ((np.abs(R) <= q90 * sig[:, None])).mean()
    print(f"intervals calibrated on out-of-fold residuals of {runs}; in-sample check coverage {100*cov:.1f}%")

    # synthetic example ear = cohort medians (for the template)
    med = {f"AC_{h}": float(np.median(d[f"ac_{h}"])) for h in AFH}
    med = {k: 5 * round(v / 5) for k, v in med.items()}
    for k, c in enumerate(NAL_COLS):
        l, b = c.split("_")[1], c.split("_")[2]; med[f"NAL{l}_{b}"] = int(round(np.median(d[c])))
    os.makedirs(OUT_DIR, exist_ok=True)
    T = lambda a: torch.tensor(np.asarray(a, dtype=np.float64))
    torch.save({"cfg": cfg, "epochs": epochs, "states": [n.state_dict() for n in nets],
                "imp_median": T(imp.statistics_), "sc_mean": T(sc.mean_), "sc_scale": T(sc.scale_),
                "band_mu": T(bmu), "band_sd": T(bsd), "feat": FEAT,
                "dm_median": T(rp[0].statistics_), "dm_mean": T(rp[1].mean_), "dm_scale": T(rp[1].scale_),
                "dm_coef": T(rp[2].coef_), "dm_intercept": float(rp[2].intercept_),
                "q90": T(q90), "sigma_p80": float(np.percentile(sig, 80)), "example": med,
                "trained_on": f"{len(d)} ears / {d.ID.nunique()} patients", "oof_runs": runs,
                "versions": {"python": sys.version.split()[0], "torch": str(torch.__version__), "sklearn": str(sklearn.__version__)}},
               BUNDLE)
    print(f"Saved {BUNDLE}")
    cmd_template()

# ----------------------------------------------------------------------------- TEMPLATE
def cmd_template():
    ex = torch.load(BUNDLE, weights_only=True)["example"] if os.path.exists(BUNDLE) else {}
    row = {"patient_id": "EXAMPLE-001", "ear": "Right", "age": 68, "sex": "Male", "bilateral_fit": "Yes",
           "device_model": "AQ beat ST 1-R", "prior_ha_use": "No", "AC_no_response": "", "BC_500": "", "BC_1000": "",
           "BC_2000": "", "BC_no_response": ""}
    for c in IN_COLS:
        if c not in row: row[c] = ex.get(c, "")
    pd.DataFrame([row])[IN_COLS].to_csv("new_patients_template.csv", index=False)
    print("Saved new_patients_template.csv (example row = synthetic median ear; replace with real values).")
    print("Columns: ear Right/Left; sex Male/Female; bilateral_fit and prior_ha_use Yes/No;")
    print("  device_model = HANSATON model name as in Noah; AC_/BC_ thresholds in dB HL;")
    print("  AC_no_response / BC_no_response = frequencies with no response, e.g. 4000,8000 (blank if none);")
    print("  BC blank if not tested; NAL.. = the 18 NAL-NL2 default gains (dB) from Scout.")

# ----------------------------------------------------------------------------- PREDICT
def cmd_predict(path):
    if not os.path.exists(BUNDLE): raise SystemExit("STOP: run 'python 16_famgain_predict.py train' first")
    B = torch.load(BUNDLE, weights_only=True)
    if not os.path.exists(path):
        raise SystemExit(f"STOP: '{path}' not found in {os.getcwd()}. Make it from new_patients_template.csv "
                         "(one row per ear), save it in this folder, or test with: predict new_patients_template.csv")
    raw = pd.read_csv(path, dtype=str).reset_index(drop=True)
    X, warn = build_features(raw)
    Xr = X.to_numpy(float)
    Xi = np.where(np.isnan(Xr), B["imp_median"].numpy(), Xr)
    Xg = (Xi - B["sc_mean"].numpy()) / B["sc_scale"].numpy()
    NALv = X[NAL_COLS].to_numpy(float)
    Xb = (band_features(Xr[:, 0:6], Xr[:, 6:12], NALv) - B["band_mu"].numpy()) / B["band_sd"].numpy()
    preds = []
    for st in B["states"]:
        net = FAMGain(Xg.shape[1], B["cfg"]["hidden"], B["cfg"]["dropout"]); net.load_state_dict(st); net.eval()
        with torch.no_grad():
            preds.append(net(*[torch.tensor(a, dtype=torch.float32) for a in (Xg, Xb, NALv)]).numpy())
    G = np.mean(preds, 0)
    Xd = np.where(np.isnan(Xr), B["dm_median"].numpy(), Xr)
    sig = np.exp(((Xd - B["dm_mean"].numpy()) / B["dm_scale"].numpy()) @ B["dm_coef"].numpy() + B["dm_intercept"])
    half = B["q90"].numpy()[None, :] * sig[:, None]
    Gr = np.rint(G)

    rows = []
    for i, r in raw.iterrows():
        g = Gr[i].reshape(3, 6)
        neg = (g[0:2] < 0).any()
        flag = sig[i] >= B["sigma_p80"]
        for k, c in enumerate(NAL_COLS):
            l, b = c.split("_")[1], c.split("_")[2]
            rows.append({"patient_id": r["patient_id"], "ear": r["ear"], "input_level_dB_SPL": int(l), "band_Hz": b,
                         "NAL_NL2_default_dB": NALv[i, k], "predicted_gain_dB": Gr[i, k],
                         "change_from_NAL_dB": Gr[i, k] - NALv[i, k],
                         "interval90_low_dB": np.floor(G[i, k] - half[i, k]), "interval90_high_dB": np.ceil(G[i, k] + half[i, k]),
                         "careful_fitting_flag": "Yes" if flag else "No", "negative_gain_flag": "Yes" if neg else "No"})
        print(f"\n=== {r['patient_id']}  {r['ear']} ear ===")
        tab = pd.DataFrame({b: [int(Gr[i, j]) for j in (k, 6 + k, 12 + k)] for k, b in enumerate(BANDS)},
                           index=["Predicted G50", "Predicted G65", "Predicted G80"])
        tab.loc["NAL-NL2 G65"] = [int(NALv[i, 6 + k]) for k in range(6)]
        tab.loc["Change at 65 dB"] = [int(Gr[i, 6 + k] - NALv[i, 6 + k]) for k in range(6)]
        print(tab.to_string())
        print(f"90% interval half-width about ±{half[i].mean():.0f} dB"
              + ("  |  CAREFUL FITTING: among the 20% most uncertain ears" if flag else ""))
        if neg: print("Note: negative gain predicted at 50/65 dB input in some band; check low-frequency settings.")
    out = pd.DataFrame(rows)
    stem = os.path.splitext(os.path.basename(path))[0]
    out.to_csv(f"{stem}_predictions.csv", index=False)
    if warn: print("\nWARNINGS:\n  " + "\n  ".join(warn))
    print(f"\nSaved {stem}_predictions.csv  ({len(raw)} ears). Research tool: the audiologist decides the final fitting.")

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "template", "predict"):
        raise SystemExit(__doc__ if __doc__ else "usage: train | template | predict file.csv")
    if sys.argv[1] == "train": cmd_train()
    elif sys.argv[1] == "template": cmd_template()
    else:
        if len(sys.argv) < 3: raise SystemExit("usage: python 16_famgain_predict.py predict new_patients.csv")
        cmd_predict(sys.argv[2])
