"""Smart Grid Energy Forecaster dashboard.  Run:  streamlit run app.py
Keep forecaster.py and the *_hourly.csv files in the same folder."""
import glob, os
import numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from forecaster import load, features, metrics, rule_engine

st.set_page_config(page_title="Smart Grid Forecaster", layout="wide")
st.title("Smart Grid Energy Consumption Forecaster and Decision Support")

files = sorted(f for f in glob.glob("*_hourly.csv") if os.path.basename(f) not in ("pjm_hourly_est.csv",))
if not files:
    st.error("No *_hourly.csv files found in this folder."); st.stop()
default_file = "PJMRTO_hourly.csv" if "PJMRTO_hourly.csv" in files else ("PJME_hourly.csv" if "PJME_hourly.csv" in files else files[0])
region_file = st.sidebar.selectbox("Region (dataset)", files, index=files.index(default_file))
model_name = st.sidebar.selectbox("Model", ["HistGradientBoosting", "Random Forest"])
peak_q = st.sidebar.slider("Peak threshold (percentile of training load)", 0.70, 0.95, 0.85, 0.01)
warn_q = st.sidebar.slider("Warning threshold (percentile)", 0.50, peak_q - 0.01, min(0.70, peak_q - 0.05), 0.01)

@st.cache_data(show_spinner="Training model...")
def run(path, model_name):
    col = pd.read_csv(path, nrows=1, sep=None, engine="python", encoding="utf-8-sig").columns[1].strip()
    df = features(load(path, col), col)
    X, y = df.drop(columns=col), df[col]; cut = int(len(df) * 0.8)
    m = (HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=42) if model_name == "HistGradientBoosting"
         else RandomForestRegressor(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42))
    m.fit(X[:cut], y[:cut])
    pred = pd.Series(m.predict(X[cut:]), index=y[cut:].index)
    naive = X["Lag_24h"][cut:]
    return col, y[:cut], y[cut:], pred, metrics(y[cut:].values, pred.values), metrics(y[cut:].values, naive.values)

col, ytr, yte, pred, mt, mn = run(region_file, model_name)
st.caption(f"Dataset: {ytr.index.min().date()} to {yte.index.max().date()}  |  Test period shown below: {yte.index.min().date()} to {yte.index.max().date()}")
thr_peak, thr_warn = ytr.quantile(peak_q), ytr.quantile(warn_q)
alerts = rule_engine(pred, thr_peak, thr_warn)

c = st.columns(5)
c[0].metric("R²", f"{mt['R2']:.3f}"); c[1].metric("MAE (MW)", f"{mt['MAE']:,.0f}")
c[2].metric("RMSE (MW)", f"{mt['RMSE']:,.0f}", f"{(mt['RMSE']/mn['RMSE']-1)*100:.0f}% vs naive", delta_color="inverse")
c[3].metric("MAPE", f"{mt['MAPE']:.2f}%"); c[4].metric("Peak threshold (MW)", f"{thr_peak:,.0f}")

d0, d1 = yte.index.min().date(), yte.index.max().date()
start = st.date_input("Start date (test period)", d0, min_value=d0, max_value=d1)
days = st.slider("Days to show", 1, 30, 7)
w0 = pd.Timestamp(start); w1 = w0 + pd.Timedelta(days=days)
a, p, al = yte[w0:w1], pred[w0:w1], alerts[w0:w1]

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(a.index, a.values, label="Actual"); ax.plot(p.index, p.values, label="Predicted")
pk = al["Status"] == "HIGH-DEMAND PEAK ALERT"
ax.scatter(p.index[pk.values], p.values[pk.values], c="red", s=16, label="Peak alert", zorder=3)
ax.axhline(thr_peak, ls="--", c="gray"); ax.set_ylabel("Load (MW)"); ax.legend(); fig.tight_layout()
st.pyplot(fig)

st.subheader("Alerts and recommendations")
show = al[al["Status"] != "NORMAL"]
st.write(f"{len(show)} actionable hours in this window.")
st.dataframe(show.round(0), use_container_width=True, height=300)
st.download_button("Download alerts CSV", alerts.to_csv().encode(), "alerts.csv")

# ---------------- Multi-day forecast (tomorrow ... 7 days ahead) ----------------
st.divider()
st.header("Multi-day forecast (up to 7 days ahead)")
from multiday import prepare, fit as md_fit, forecast as md_forecast, daily_summary, evaluate as md_eval

@st.cache_resource(show_spinner="Training the multi-day model (about a minute, one time per region)...")
def md_train(path):
    c = pd.read_csv(path, nrows=1, sep=None, engine="python", encoding="utf-8-sig").columns[1].strip()
    s, r24, r168 = prepare(path, c)
    return s, r24, r168, md_fit(s, r24, r168)

s_md, r24_md, r168_md, m_md = md_train(region_file)
last_known = s_md.dropna().index[-1]                       # last hour that has real data
first_ok = s_md.index[m_md["cut"]].normalize()
st.caption(f"Pick the last day whose data the forecast may use. The forecast covers the days AFTER it. "
           f"Latest data in this file: {last_known:%d %b %Y %H:%M}.")
o_date = st.date_input("Last known day (forecast starts after this day)", (last_known - pd.Timedelta(days=8)).date(),
                       min_value=first_ok.date(), max_value=last_known.date(), key="md_origin")
n_days = st.slider("Days ahead", 1, 7, 7, key="md_days")
origin = min(pd.Timestamp(o_date) + pd.Timedelta(hours=23), last_known)
beyond = origin >= last_known
fc = md_forecast(m_md, s_md, r24_md, r168_md, origin, n_days); fc["Actual_MW"] = s_md.reindex(fc.index).values
if beyond:
    st.info(f"This forecast starts after the last data point ({last_known:%d %b %Y %H:%M}), so it is a real forecast: "
            f"there are no actual values to compare with yet.")
else:
    st.caption("Actual load is drawn where the data already exists, so you can compare forecast and actual.")

fig2, ax2 = plt.subplots(figsize=(12, 4))
ax2.fill_between(fc.index, fc.Low_10, fc.High_90, alpha=0.25, label="80% range")
ax2.plot(fc.index, fc.Predicted_MW, label="Forecast"); ax2.plot(fc.index, fc.Actual_MW, label="Actual", alpha=0.8)
ax2.axhline(m_md["thr"]["peak"], ls="--", c="gray"); ax2.set_ylabel("Load (MW)"); ax2.legend(); fig2.tight_layout()
st.pyplot(fig2)
st.subheader("Day-by-day outlook and recommendation")
cnt = fc.groupby(fc.index.normalize()).size()
full = fc[fc.index.normalize().isin(cnt[cnt == 24].index)]       # list complete days only
if len(full): st.dataframe(daily_summary(full, m_md["thr"]), use_container_width=True)
st.caption("Only complete 24-hour days are listed.")
st.subheader("How accuracy changes with distance ahead")
st.dataframe(md_eval(m_md, s_md, r24_md, r168_md).round(2), use_container_width=True)