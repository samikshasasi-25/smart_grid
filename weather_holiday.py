"""Does adding HOLIDAY and WEATHER features reduce the error?  (day-ahead setting, 24 h ahead)
Run (after convert_arimancy.py has created PJMRTO_features.csv):
    python weather_holiday.py
Output folder 'weather_holiday': results.csv, holiday_error.png
Every load-based input is at least 24 hours old, so the model could be run the day before.
Weather and holiday columns are taken at the TARGET hour: holidays are known in advance; the weather in this
dataset is the observed weather, i.e. it acts like a perfect weather forecast. A real system would plug in a forecast.
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

OUT = "weather_holiday"; os.makedirs(OUT, exist_ok=True)
df = pd.read_csv("PJMRTO_features.csv", parse_dates=["Datetime"]).set_index("Datetime").sort_index()
df = df[~df.index.duplicated()].asfreq("h")
y = df["PJMRTO_MW"]

X = pd.DataFrame(index=df.index)
X["hour"] = df.index.hour; X["dow"] = df.index.day_of_week; X["month"] = df.index.month
X["weekend"] = (df.index.day_of_week >= 5).astype(int)
X["lag_24"] = y.shift(24); X["lag_48"] = y.shift(48); X["lag_168"] = y.shift(168)
X["mean_24_48"] = y.shift(25).rolling(24).mean()           # window t-48 ... t-25

hol_col = "is_holiday_observed" if "is_holiday_observed" in df else None
H = pd.DataFrame(index=df.index)
if hol_col:
    h = df[hol_col].astype(float).fillna(0)
    day = h.groupby(df.index.normalize()).max()
    d = pd.Series(df.index.normalize(), index=df.index)
    H["holiday"] = h.values
    H["day_before_holiday"] = d.map(day.shift(-1)).fillna(0).values
    H["day_after_holiday"] = d.map(day.shift(1)).fillna(0).values
weather_cols = [c for c in ["temp_pop_wt_c", "apparent_temp_pop_wt_c", "hdh_65", "cdh_65",
                            "shortwave_radiation_pop_wt_wm2", "cloud_cover_pop_wt_pct", "snowfall_pop_wt_cm"] if c in df.columns]
W = df[weather_cols]

variants = {"A. Baseline (calendar + past load)": X,
            "B. + holidays": X.join(H),
            "C. + weather": X.join(W),
            "D. + holidays + weather": X.join(H).join(W)}

ok = X.notna().all(axis=1) & y.notna()
n = ok.sum(); idx = np.where(ok.values)[0]; cut = idx[int(n * 0.8)]
train = ok & (np.arange(len(ok)) < cut); test = ok & (np.arange(len(ok)) >= cut)
if "demand_is_imputed" in df.columns:                      # judge accuracy on real measurements only
    test = test & ~df["demand_is_imputed"].fillna(False).astype(bool)
is_hol = (H["holiday"] == 1) if hol_col else pd.Series(False, index=df.index)
top5 = y > y[train].quantile(0.95)

rows, preds = [], {}
for name, F in variants.items():
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, random_state=42).fit(F[train], y[train])
    p = pd.Series(m.predict(F[test]), index=F.index[test]); preds[name] = p; yt = y[test]
    ht = is_hol[test]; tt = top5[test]
    rows.append({"Variant": name, "MAE_MW": mean_absolute_error(yt, p), "RMSE_MW": mean_squared_error(yt, p) ** 0.5,
                 "R2": r2_score(yt, p), "MAPE_%": float(np.mean(np.abs((yt - p) / yt)) * 100),
                 "Holiday_MAE_MW": mean_absolute_error(yt[ht], p[ht]) if ht.any() else np.nan,
                 "Top5pct_load_MAE_MW": mean_absolute_error(yt[tt], p[tt]) if tt.any() else np.nan})
R = pd.DataFrame(rows).round(3); R.to_csv(f"{OUT}/results.csv", index=False)
base = R.iloc[0]
R["MAE_change_%"] = ((R.MAE_MW / base.MAE_MW - 1) * 100).round(1)
R["Holiday_MAE_change_%"] = ((R.Holiday_MAE_MW / base.Holiday_MAE_MW - 1) * 100).round(1)
R.to_csv(f"{OUT}/results.csv", index=False); print(R.to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
short = [v.split(".")[0] for v in R.Variant]
ax[0].bar(short, R.MAE_MW, color="#A4161A"); ax[0].set_title("Overall MAE (MW)")
ax[1].bar(short, R.Holiday_MAE_MW, color="#888888"); ax[1].set_title("MAE on holidays (MW)")
for a_ in ax: a_.set_xlabel("Variant: A baseline, B +holidays, C +weather, D +both")
fig.tight_layout(); fig.savefig(f"{OUT}/holiday_error.png", dpi=130)