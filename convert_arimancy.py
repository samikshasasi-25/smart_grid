"""Convert the Hugging Face / Kaggle dataset 'Arimancy/pjm-demand-weather' into our project format.
Usage:  python convert_arimancy.py pjm_demand_weather_hourly_v1.csv
Creates:
  PJMRTO_hourly.csv    Datetime (local Eastern time, no timezone), PJMRTO_MW   <- works with forecaster.py / evaluate.py / multiday.py / app.py
  PJMRTO_features.csv  the same plus temperature, holiday and other columns       <- for the weather + holiday upgrade
"""
import sys
import pandas as pd

src = sys.argv[1]
df = pd.read_parquet(src) if src.lower().endswith(".parquet") else pd.read_csv(src)
print("Rows:", len(df), "| columns:", len(df.columns))
t = pd.to_datetime(df["datetime_utc"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)  # local wall-clock time
df = df.assign(Datetime=t).sort_values("Datetime")
df = df[df["demand_mwh"].notna() & (df["demand_mwh"] > 0)].drop_duplicates("Datetime")   # drops the repeated fall-back hour
df[["Datetime"]].assign(PJMRTO_MW=df["demand_mwh"]).to_csv("PJMRTO_hourly.csv", index=False)
keep = ["Datetime", "demand_mwh", "temp_pop_wt_c", "apparent_temp_pop_wt_c", "shortwave_radiation_pop_wt_wm2",
        "cloud_cover_pop_wt_pct", "snowfall_pop_wt_cm", "hdh_65", "cdh_65", "is_holiday_observed",
        "is_holiday_statutory", "demand_source", "demand_is_imputed", "weather_is_preliminary"]
df[[c for c in keep if c in df.columns]].rename(columns={"demand_mwh": "PJMRTO_MW"}).to_csv("PJMRTO_features.csv", index=False)
print(f"Wrote PJMRTO_hourly.csv and PJMRTO_features.csv: {len(df)} rows, {df.Datetime.min()} to {df.Datetime.max()}")