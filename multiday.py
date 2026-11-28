"""Multi-day (up to 7 days / 168 h) direct forecasting for the Smart Grid project.
Direct strategy: ONE model learns 'forecast horizon h' as a feature, and every input is something
that is already known at the forecast origin (no future values, no recursive error build-up).

Run:  python multiday.py --csv PJME_hourly.csv --col PJME_MW --origin 2018-07-20
      -> multiday/ : accuracy_by_horizon.csv/.png, forecast_<origin>.csv/.png, daily_summary_<origin>.csv
"""
import argparse, os, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from forecaster import load

MAXH = 168
GRID = [1, 2, 3, 6, 12, 18, 24, 36, 48, 60, 72, 96, 120, 144, 168]
FEATS = ["h", "hour", "dow", "month", "weekend", "lag_week", "lag_day", "level_now", "mean24", "mean168"]

def prepare(csv, col):
    df = load(csv, col).asfreq("h")                 # regular hourly index; gaps stay NaN
    s = df[col]
    return s, s.rolling(24, min_periods=12).mean(), s.rolling(168, min_periods=84).mean()

def make_X(idx, S, R24, R168, o, h):
    """o = origin positions (int array), h = horizon in hours (int array). Only uses data at positions <= o."""
    o = np.asarray(o); h = np.asarray(h)
    tpos = o + h
    kw = np.ceil(h / 168).astype(int); kd = np.ceil(h / 24).astype(int)
    T = idx[0] + pd.to_timedelta(tpos, unit="h")
    return pd.DataFrame({"h": h, "hour": T.hour, "dow": T.day_of_week, "month": T.month,
                         "weekend": (T.day_of_week >= 5).astype(int),
                         "lag_week": S[tpos - 168 * kw], "lag_day": S[tpos - 24 * kd],
                         "level_now": S[o], "mean24": R24[o], "mean168": R168[o]})

def fit(s, r24, r168, frac=0.25, seed=42, iters=200):
    idx = s.index; S, R24, R168 = s.values, r24.values, r168.values
    n = len(S); cut = int(n * 0.8); rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for h in GRID:
        o = np.arange(168 * 2, cut - h)                       # targets stay inside training period
        o = o[rng.random(len(o)) < frac]
        X = make_X(idx, S, R24, R168, o, np.full(len(o), h)); y = S[o + h]
        ok = ~np.isnan(y); Xs.append(X[ok]); ys.append(y[ok])
    X, y = pd.concat(Xs), np.concatenate(ys)
    kw = dict(max_iter=iters, learning_rate=0.1, max_leaf_nodes=63, random_state=seed)
    mid = HistGradientBoostingRegressor(**kw).fit(X, y)
    # --- calibrated 80% band: residual quantiles measured on a validation slice the band-model never saw ---
    vstart = int(n * 0.72); Xa, ya = [], []
    for h in GRID:                                            # model A: targets only before the validation slice
        o = np.arange(168 * 2, vstart - h); o = o[rng.random(len(o)) < frac]
        Xh = make_X(idx, S, R24, R168, o, np.full(len(o), h)); yh = S[o + h]; ok = ~np.isnan(yh)
        Xa.append(Xh[ok]); ya.append(yh[ok])
    A = HistGradientBoostingRegressor(**kw).fit(pd.concat(Xa), np.concatenate(ya))
    q10, q90 = [], []
    for h in GRID:
        o = np.arange(vstart - h, cut - h); o = o[o >= 336]; yv = S[o + h]; ok = ~np.isnan(yv)
        res = yv[ok] - A.predict(make_X(idx, S, R24, R168, o[ok], np.full(ok.sum(), h)))
        q10.append(np.quantile(res, 0.10)); q90.append(np.quantile(res, 0.90))
    thr = {"peak": float(np.nanquantile(S[:cut], 0.85)), "warn": float(np.nanquantile(S[:cut], 0.70))}
    return {"mid": mid, "q10": np.array(q10), "q90": np.array(q90), "thr": thr, "cut": cut}

def band(models, mid, h):
    return mid + np.interp(h, GRID, models["q10"]), mid + np.interp(h, GRID, models["q90"])

def forecast(models, s, r24, r168, origin, days=7):
    """Forecast the `days`*24 hours after `origin` (a Timestamp = last hour whose load is known)."""
    idx = s.index; o = int(idx.get_loc(pd.Timestamp(origin)))
    h = np.arange(1, days * 24 + 1); X = make_X(idx, s.values, r24.values, r168.values, np.full(len(h), o), h)
    T = pd.Timestamp(origin) + pd.to_timedelta(h, unit="h")
    mid = models["mid"].predict(X); lo, hi = band(models, mid, h)
    out = pd.DataFrame({"Predicted_MW": mid, "Low_10": lo, "High_90": hi, "Horizon_h": h}, index=T)
    return out

def daily_summary(fc, thr):
    g = fc.groupby(fc.index.normalize()); rows = []
    for d, x in g:
        pk = x.Predicted_MW.max()
        st = "HIGH-DEMAND DAY" if pk > thr["peak"] else "WARNING DAY" if pk > thr["warn"] else "NORMAL"
        act = {"HIGH-DEMAND DAY": "Plan demand response; shift heavy loads away from the peak hour",
               "WARNING DAY": "Pre-cool/pre-heat; defer non-critical loads", "NORMAL": "No action"}[st]
        rows.append({"Date": d.date(), "Peak_MW": round(pk), "Peak_Hour": x.Predicted_MW.idxmax().hour,
                     "Mean_MW": round(x.Predicted_MW.mean()), "Status": st, "Recommendation": act})
    return pd.DataFrame(rows)

def evaluate(models, s, r24, r168, hs=(1, 6, 12, 24, 48, 72, 120, 168)):
    idx = s.index; S = s.values; n = len(S); cut = models["cut"]; rows = []
    for h in hs:
        o = np.arange(max(cut - h, 336), n - h); y = S[o + h]; ok = ~np.isnan(y)
        o, y = o[ok], y[ok]; X = make_X(idx, S, r24.values, r168.values, o, np.full(len(o), h))
        p = models["mid"].predict(X); lo, hi = band(models, p, h)
        nv = X["lag_week"].values if h <= 168 else None; okn = ~np.isnan(nv)
        mae = np.mean(np.abs(y - p)); rmse = math.sqrt(np.mean((y - p) ** 2))
        r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2); mape = np.mean(np.abs((y - p) / y)) * 100
        rows.append({"Horizon_h": h, "Horizon": f"{h} h" if h < 24 else f"{h//24} day{'s' if h > 24 else ''}",
                     "MAE_MW": mae, "RMSE_MW": rmse, "R2": r2, "MAPE_%": mape,
                     "Weekly_naive_MAE_MW": np.mean(np.abs(y[okn] - nv[okn])),
                     "Band80_coverage_%": np.mean((y >= lo) & (y <= hi)) * 100})
    return pd.DataFrame(rows)

def main(a):
    os.makedirs(a.out, exist_ok=True)
    s, r24, r168 = prepare(a.csv, a.col)
    print("Training (one-time, about a minute)..."); m = fit(s, r24, r168)
    ev = evaluate(m, s, r24, r168); ev.round(3).to_csv(f"{a.out}/accuracy_by_horizon.csv", index=False)
    print(ev.round(3).to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ev.Horizon_h, ev.MAE_MW, "o-", label="Model"); ax[0].plot(ev.Horizon_h, ev.Weekly_naive_MAE_MW, "s--", label="Same hour last week")
    ax[0].set_xlabel("Forecast horizon (hours ahead)"); ax[0].set_ylabel("MAE (MW)"); ax[0].set_title("Error grows with horizon"); ax[0].legend()
    ax[1].plot(ev.Horizon_h, ev.R2, "o-", c="green"); ax[1].set_xlabel("Forecast horizon (hours ahead)"); ax[1].set_ylabel("R²"); ax[1].set_title("R² by horizon")
    fig.tight_layout(); fig.savefig(f"{a.out}/accuracy_by_horizon.png", dpi=130); plt.close(fig)

    origin = pd.Timestamp(a.origin) if a.origin else s.index[-1 - 7 * 24]
    fc = forecast(m, s, r24, r168, origin, a.days); fc["Actual_MW"] = s.reindex(fc.index).values
    tag = origin.strftime("%Y-%m-%d"); fc.round(0).to_csv(f"{a.out}/forecast_{tag}.csv")
    ds = daily_summary(fc, m["thr"]); ds.to_csv(f"{a.out}/daily_summary_{tag}.csv", index=False)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.fill_between(fc.index, fc.Low_10, fc.High_90, alpha=0.25, label="80% range")
    ax.plot(fc.index, fc.Predicted_MW, label="Forecast"); ax.plot(fc.index, fc.Actual_MW, label="Actual", alpha=0.8)
    ax.axhline(m["thr"]["peak"], ls="--", c="gray"); ax.set_title(f"{a.days}-day forecast from {tag}"); ax.set_ylabel("Load (MW)"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/forecast_{tag}.png", dpi=130); plt.close(fig)
    print("\n", ds.to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", default="PJME_hourly.csv"); ap.add_argument("--col", default="PJME_MW")
    ap.add_argument("--origin", default=None, help="last known hour, e.g. 2018-07-20 (default: 7 days before data ends)")
    ap.add_argument("--days", type=int, default=7); ap.add_argument("--out", default="multiday")
    main(ap.parse_args())