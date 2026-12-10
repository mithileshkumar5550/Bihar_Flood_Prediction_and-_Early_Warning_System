"""Step 1 (optional): raw CSV -> cleaned daily features + rainfall tables in artifacts/.
Usage: python prepare_data.py path/to/Bihar_Unified_Rainfall_WaterLevel_Dataset.csv [official_levels.csv]"""
import os, sys, warnings
import numpy as np, pandas as pd
from flood_core import *
MIN_DYNAMIC_RANGE = 1.0
warnings.filterwarnings("ignore")

CSV = sys.argv[1] if len(sys.argv) > 1 else "Bihar_Unified_Rainfall_WaterLevel_Dataset.csv"
ART = "artifacts"

cols = ["dataset_type", "observation_datetime", "district", "station", "latitude", "longitude", "rainfall_mm",
        "temporal_label", "Station", "District", "Latitude", "Longitude", "Data Acquisition Time",
        "River Water Level Telemetry Hourly (meter)"]
OFFICIAL = {}
_of = sys.argv[2] if len(sys.argv) > 2 else "official_levels.csv"
if os.path.exists(_of):   # optional: station,danger_level_m  (official flood/danger level on the same datum as the gauge readings)
    _o = pd.read_csv(_of).dropna(subset=["danger_level_m"])
    OFFICIAL = dict(zip(_o.station.str.strip(), _o.danger_level_m.astype(float)))
    print("official danger levels loaded for:", sorted(OFFICIAL))
raw = pd.read_csv(CSV, usecols=cols, dtype=str)

# ------------------------------------------------------------------ rainfall climatology
r = raw[raw.dataset_type == "rainfall"].copy()
r["t"] = pd.to_datetime(r.observation_datetime, errors="coerce")
r["rf"] = pd.to_numeric(r.rainfall_mm, errors="coerce").clip(lower=0)
r["lat"], r["lon"] = pd.to_numeric(r.latitude, errors="coerce"), pd.to_numeric(r.longitude, errors="coerce")
r = r.dropna(subset=["t", "rf"])
rd = r[r.temporal_label == "daily"]
rd = rd.assign(day=rd.t.dt.normalize()).groupby(["station", "district", "day"], as_index=False).agg(
    rf=("rf", "sum"), lat=("lat", "first"), lon=("lon", "first"))
rd["year"], rd["month"] = rd.day.dt.year, rd.day.dt.month
st_month = rd.groupby(["station", "year", "month"]).rf.sum().groupby(["station", "month"]).mean().unstack()
rst = rd.groupby("station").agg(district=("district", "first"), lat=("lat", "first"), lon=("lon", "first"),
                                days=("rf", "size"), mean_daily=("rf", "mean")).dropna(subset=["lat", "lon"])
rst.to_csv(f"{ART}/rain_stations.csv")
dist_month = rd.groupby(["district", "year", "month"]).rf.sum().groupby(["district", "month"]).mean().unstack().round(1)
dist_month.to_csv(f"{ART}/rain_district_monthly.csv")
rd.groupby(["year"]).rf.sum().div(rd.groupby("year").station.nunique()).round(0).rename("mm_per_station").to_csv(f"{ART}/rain_annual.csv")
rd[rd.rf >= 64.5].groupby(["district", "year"]).size().rename("heavy_days").reset_index().to_csv(f"{ART}/rain_heavy_days.csv", index=False)

def nearest_rain(lat, lon, k=3):
    d = np.hypot(rst.lat - lat, (rst.lon - lon) * np.cos(np.radians(lat)))
    ids = d.nsmallest(k).index
    m = st_month.loc[ids].mean()
    return {int(k_): float(v) for k_, v in m.items()}

# ------------------------------------------------------------------ water level -> daily segments
w = raw[raw.dataset_type == "water_level"].copy()
w["t"] = pd.to_datetime(w["Data Acquisition Time"], format="%d-%m-%Y %H:%M", errors="coerce")
w["wl"] = pd.to_numeric(w["River Water Level Telemetry Hourly (meter)"], errors="coerce")
w = w[(w.t >= "2021-01-01")].dropna(subset=["t", "wl"]).rename(columns={"Station": "st", "District": "dist"})
w["lat"], w["lon"] = pd.to_numeric(w.Latitude, errors="coerce"), pd.to_numeric(w.Longitude, errors="coerce")
meta = w.groupby("st").agg(district=("dist", "first"), lat=("lat", "first"), lon=("lon", "first"))
w = w.drop_duplicates(["st", "t"]).sort_values(["st", "t"])

frames, seg_info = [], []
for st, g in w.groupby("st"):
    d = daily_from_hourly(g.set_index("t").wl)
    d = d.loc[d["mean"].first_valid_index():d["mean"].last_valid_index()]
    sid = segment_ids(d)
    for k, s in d.groupby(sid):
        s = s.copy()
        if s["mx"].notna().sum() < MIN_SEGMENT_DAYS or s["mx"].std() < MIN_SEGMENT_STD:
            continue
        if (s["mx"].quantile(.99) - s["mx"].median()) < MIN_DYNAMIC_RANGE:   # pond-like gauge: no real river stage dynamics
            continue
        thr = max(s["mx"].quantile(FLOOD_PCTL), s["mx"].median() + MIN_RISE_ABOVE_MEDIAN)
        src = "proxy (90th pct)"
        lv = OFFICIAL.get(st)
        if lv is not None:
            if s["mx"].median() < lv <= s["mx"].median() + 15:   # datum compatible with this segment
                thr, src = lv, "official"
            else:
                print(f"  ! {st} segment median {s['mx'].median():.1f} m vs official {lv} m - datum mismatch, using proxy")
        scale = max(s["mx"].quantile(.95) - s["mx"].quantile(.05), 0.5)
        s["thr"], s["scale"] = thr, scale
        la, lo = meta.loc[st, ["lat", "lon"]]
        f = add_features(s, nearest_rain(la, lo), la, lo)
        f["mx"], f["thr"], f["scale"], f["mean"], f["mn"] = s["mx"], thr, scale, s["mean"], s["mn"]
        for h in HORIZONS:
            f[f"y{h}"] = (s["mx"].shift(-h) > thr).astype(float).where(s["mx"].shift(-h).notna())
            f[f"g{h}"] = (s["mx"].shift(-h) - thr)
        fut = pd.concat([s["mx"].shift(-k) for k in range(1, 8)], axis=1)
        f["w7"] = ((fut.max(axis=1) > thr)).astype(float).where(fut.notna().sum(axis=1) >= 6)   # any flood day within next 7 days
        f["station"], f["district"], f["segment"] = st, meta.loc[st, "district"], f"{st}#{k}"
        frames.append(f.dropna(subset=["gap"]))
        seg_info.append(dict(segment=f"{st}#{k}", station=st, start=s.index.min().date(), end=s.index.max().date(),
                             days=int(s.mx.notna().sum()), flood_stage_m=round(thr, 2), stage_source=src, median_m=round(s.mx.median(), 2)))
# remove the 2022 "commissioning" regime (all gauges flat at ~12-14 m before Apr-2023: placeholder values, not river stage)
seginfo = pd.DataFrame(seg_info)
bad = set(seginfo[(seginfo["median_m"].between(11.5, 14.5)) & (pd.to_datetime(seginfo["end"]) <= "2023-04-10")].segment)
print("dropped placeholder-regime segments:", len(bad))
seg_info = [s for s in seg_info if s["segment"] not in bad]
frames = [f for f in frames if f["segment"].iloc[0] not in bad]
data = add_regional(pd.concat(frames).rename_axis("date").reset_index())
data = data.set_index("date")
data.index.name = "date"
data = data.reset_index()
print(f"clean daily rows: {len(data):,} | segments: {len(seg_info)} | stations: {data.station.nunique()}")
pd.DataFrame(seg_info).to_csv(f"{ART}/segments.csv", index=False)
data.to_parquet(f"{ART}/daily_features.parquet", index=False)

meta.to_csv(f"{ART}/stations.csv")
print("saved cleaned data -> now run: python train_model.py")
