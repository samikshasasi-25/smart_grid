"""Review 3: tuning, multi-region validation and result analysis.
Run:  python evaluate.py            (all *_hourly.csv in this folder)
Outputs (folder 'review3'): region_results.csv, tuning.csv, region_comparison.png,
                            holiday_extreme_analysis.csv, error_by_hour.png
"""
import glob, os, time, json, argparse
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from pandas.tseries.holiday import USFederalHolidayCalendar
from forecaster import load, features, metrics

ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*", help="run only these files, e.g. PJME_hourly.csv, and merge into saved results")
args = ap.parse_args()
OUT = "review3"; os.makedirs(OUT, exist_ok=True)
files = sorted(f for f in glob.glob("*_hourly.csv") if os.path.basename(f) != "pjm_hourly_est.csv")
if args.only: files = [f for f in files if os.path.basename(f) in args.only]
GRID = {"learning_rate": [0.1, 0.2], "max_iter": [300, 600], "max_leaf_nodes": [31, 63]}

rows, tune_rows, store = [], [], {}
for f in files:
    t0 = time.time()
    col = pd.read_csv(f, nrows=1, sep=None, engine="python", encoding="utf-8-sig").columns[1].strip()
    region = col.replace("_MW", "")
    df = features(load(f, col), col); X, y = df.drop(columns=col), df[col]
    cut = int(len(df) * 0.8); Xtr, Xte, ytr, yte = X[:cut], X[cut:], y[:cut], y[cut:]
    thr = ytr.quantile(0.85)

    res = {"Naive": Xte["Lag_24h"].values}
    rf = RandomForestRegressor(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42).fit(Xtr, ytr)
    res["RandomForest"] = rf.predict(Xte)
    hgb = HistGradientBoostingRegressor(random_state=42).fit(Xtr, ytr)
    res["HGB (default)"] = hgb.predict(Xte)
    gs = GridSearchCV(HistGradientBoostingRegressor(random_state=42), GRID, cv=TimeSeriesSplit(3),
                      scoring="neg_root_mean_squared_error", n_jobs=-1).fit(Xtr, ytr)
    res["HGB (tuned)"] = gs.predict(Xte)
    tune_rows.append({"Region": region, **gs.best_params_, "CV_RMSE": -gs.best_score_})

    for name, p in res.items():
        m = metrics(yte.values, p)
        act, flag = yte.values > thr, p > thr
        tp = (act & flag).sum(); fp = (~act & flag).sum(); fn = (act & ~flag).sum()
        rows.append({"Region": region, "Model": name, "Hours": len(df), **m,
                     "PeakPrecision": tp / max(tp + fp, 1), "PeakRecall": tp / max(tp + fn, 1)})
    store[region] = (yte, pd.Series(res["HGB (tuned)"], index=yte.index), thr)
    print(f"{region}: done in {time.time()-t0:.0f}s, best {gs.best_params_}", flush=True)

R = pd.DataFrame(rows); T = pd.DataFrame(tune_rows)
if args.only and os.path.exists(f"{OUT}/region_results.csv"):   # merge with earlier full run
    R = pd.concat([pd.read_csv(f"{OUT}/region_results.csv").query("Region not in @R.Region.unique()"), R])
    T = pd.concat([pd.read_csv(f"{OUT}/tuning.csv").query("Region not in @T.Region.unique()"), T])
R.to_csv(f"{OUT}/region_results.csv", index=False); T.to_csv(f"{OUT}/tuning.csv", index=False)

# comparison chart: R2 by region, naive vs tuned
piv = R[R.Model.isin(["Naive", "HGB (tuned)"])].pivot(index="Region", columns="Model", values="R2")
ax = piv.plot.bar(figsize=(10, 4), ylim=(0.5, 1.0)); ax.set_ylabel("R²"); ax.set_title("Test R² by region: naive vs tuned HistGradientBoosting")
plt.tight_layout(); plt.savefig(f"{OUT}/region_comparison.png", dpi=130); plt.close()

# result analysis on PJME: holidays, weekends, extreme hours, hourly error
yte, p, thr = store["PJME"]; err = (yte - p).abs()
hol = USFederalHolidayCalendar().holidays(yte.index.min(), yte.index.max())
is_hol = pd.Series(yte.index.normalize().isin(hol), index=yte.index)
q95 = yte.quantile(0.95)
seg = {"All hours": err, "Weekdays": err[yte.index.day_of_week < 5], "Weekends": err[yte.index.day_of_week >= 5],
       "US federal holidays": err[is_hol], "Non-holidays": err[~is_hol],
       "Top 5% load hours": err[yte > q95], "Summer (Jun-Aug)": err[yte.index.month.isin([6, 7, 8])],
       "Winter (Dec-Feb)": err[yte.index.month.isin([12, 1, 2])]}
A = pd.DataFrame({"MAE_MW": {k: v.mean() for k, v in seg.items()}, "Hours": {k: len(v) for k, v in seg.items()}}).round(0)
A.to_csv(f"{OUT}/holiday_extreme_analysis.csv"); print(A)
err.groupby(err.index.hour).mean().plot(figsize=(7, 3.5), title="PJME tuned model: MAE by hour of day"); plt.ylabel("MAE (MW)")
plt.tight_layout(); plt.savefig(f"{OUT}/error_by_hour.png", dpi=130); plt.close()
print(R[R.Model == "HGB (tuned)"][["Region", "MAE", "RMSE", "R2", "MAPE", "PeakPrecision", "PeakRecall"]].round(3).to_string(index=False))