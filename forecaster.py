"""Smart Grid Energy Consumption Forecaster & Decision Support System
Review 2 pipeline: features -> models -> peak reasoning engine -> evaluation -> plots
Run:  python forecaster.py --csv PJME_hourly.csv --col PJME_MW
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def load(csv, col):
    df = pd.read_csv(csv, sep=None, engine="python", encoding="utf-8-sig")  # auto-detects comma, semicolon or tab
    df.columns = [c.strip() for c in df.columns]
    print("Columns found:", list(df.columns))
    dt = df.columns[0]                                  # first column = timestamp
    val = col if col in df.columns else df.columns[1]   # fall back to 2nd column
    df = df[[dt, val]].rename(columns={dt: "Datetime", val: col})
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").drop_duplicates("Datetime").set_index("Datetime")
    df = df.asfreq("h")                      # expose missing hours
    df[col] = df[col].interpolate(limit=6)   # fill only short gaps
    return df.dropna()

def features(df, col):
    d = df.copy()
    d["Hour"] = d.index.hour; d["DayOfWeek"] = d.index.day_of_week
    d["Month"] = d.index.month; d["IsWeekend"] = (d.index.day_of_week >= 5).astype(int)
    d["Lag_24h"] = d[col].shift(24); d["Lag_168h"] = d[col].shift(168)
    # shift(1) first => the window never contains the current hour (no leakage)
    d["Rolling_Mean_24h"] = d[col].shift(1).rolling(24).mean()
    return d.dropna()

def metrics(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=mean_squared_error(y, p) ** 0.5,
                R2=r2_score(y, p), MAPE=float(np.mean(np.abs((y - p) / y)) * 100))

def rule_engine(pred, thr_peak, thr_warn):
    """Knowledge-reasoning layer: IF-THEN rules over predicted load + time context."""
    out = []
    for ts, v in pred.items():
        if v > thr_peak:
            out.append((ts, v, "HIGH-DEMAND PEAK ALERT", "Shift heavy HVAC/industrial load; start demand response"))
        elif v > thr_warn:
            out.append((ts, v, "WARNING", "Pre-cool/pre-heat early; defer non-critical loads"))
        elif ts.hour in (1, 2, 3, 4) and v < pred.quantile(0.25):
            out.append((ts, v, "OFF-PEAK OPPORTUNITY", "Schedule batch jobs / EV charging now"))
        else:
            out.append((ts, v, "NORMAL", "No action"))
    return pd.DataFrame(out, columns=["Datetime", "Predicted_MW", "Status", "Recommendation"]).set_index("Datetime")

def main(a):
    os.makedirs(a.out, exist_ok=True)
    df = features(load(a.csv, a.col), a.col)
    X, y = df.drop(columns=a.col), df[a.col]
    cut = int(len(df) * 0.8)
    Xtr, Xte, ytr, yte = X[:cut], X[cut:], y[:cut], y[cut:]
    thr_peak = ytr.quantile(0.85); thr_warn = ytr.quantile(0.70)   # thresholds from TRAIN only

    models = {
        "Naive (Lag_24h)": None,
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=42),
    }
    res, preds = {}, {}
    for n, m in models.items():
        p = Xte["Lag_24h"].values if m is None else m.fit(Xtr, ytr).predict(Xte)
        preds[n] = pd.Series(p, index=yte.index); res[n] = metrics(yte.values, p)
    best = min((k for k in res if k != "Naive (Lag_24h)"), key=lambda k: res[k]["RMSE"])
    pb = preds[best]

    # peak-alert classification quality (rule vs actual peaks)
    act = yte > thr_peak; flag = pb > thr_peak
    tp = int((act & flag).sum()); fp = int((~act & flag).sum()); fn = int((act & ~flag).sum())
    res["Peak alerts (best model)"] = dict(precision=tp/max(tp+fp,1), recall=tp/max(tp+fn,1),
                                           threshold_MW=float(thr_peak))
    alerts = rule_engine(pb, thr_peak, thr_warn)
    alerts.to_csv(f"{a.out}/alerts.csv")
    json.dump({"best_model": best, "results": res}, open(f"{a.out}/metrics.json", "w"), indent=2)

    # plots
    w = slice(0, 24 * 14)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(yte.index[w], yte.values[w], label="Actual"); ax.plot(pb.index[w], pb.values[w], label=f"Predicted ({best})")
    pk = alerts.iloc[w]["Status"] == "HIGH-DEMAND PEAK ALERT"
    ax.scatter(pb.index[w][pk.values], pb.values[w][pk.values], c="red", s=14, label="Peak alert", zorder=3)
    ax.axhline(thr_peak, ls="--", c="gray"); ax.set_title("Actual vs Predicted load (first 14 test days)"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/actual_vs_pred.png", dpi=130); plt.close(fig)

    imp = pd.Series(models["Random Forest"].feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4)); imp.plot.barh(ax=ax); ax.set_title("Random Forest feature importance")
    fig.tight_layout(); fig.savefig(f"{a.out}/feature_importance.png", dpi=130); plt.close(fig)

    err = (yte - pb)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    err.plot.hist(bins=60, ax=axs[0], title="Residuals (MW)")
    err.abs().groupby(err.index.hour).mean().plot(ax=axs[1], title="MAE by hour of day")
    fig.tight_layout(); fig.savefig(f"{a.out}/error_analysis.png", dpi=130); plt.close(fig)

    print(json.dumps({"best": best, "results": res, "rows": len(df)}, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="/mnt/user-data/uploads/PJME_hourly.csv")
    ap.add_argument("--col", default="PJME_MW"); ap.add_argument("--out", default="outputs")
    main(ap.parse_args())
