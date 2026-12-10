"""Shared data-cleaning + feature-engineering logic for the Bihar flood project."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

HORIZONS = (1, 2, 3)            # forecast lead time in days
FLOOD_PCTL = 0.90               # flood stage = 90th pct of a gauge segment's daily-max level
MIN_RISE_ABOVE_MEDIAN = 0.5     # ...and at least 0.5 m above the segment median
BREAK_JUMP_M = 2.0              # datum / sensor-reset detection threshold (metres)
MIN_SEGMENT_DAYS = 120
MIN_SEGMENT_STD = 0.25          # flat (weir / dam / dead sensor) segments are discarded

FEATURES = [
    "gap", "gap_mean", "gap_min", "gap_n", "sd", "rng",
    "lag1", "lag2", "lag3", "lag5", "lag7", "lag14",
    "rm3", "rm7", "rm14", "rm30", "rmax7", "rmax14", "rmin7",
    "d1", "d3", "d7", "acc", "above7", "above30",
    "doy_sin", "doy_cos", "month", "monsoon",
    "rain_cur", "rain_prev", "lat", "lon",
    "ext1", "ext3", "reg_gap_n", "reg_flood_frac", "reg_d3", "reg_n",
]

NICE = {
    "gap": "Level vs flood stage (today, m)", "gap_mean": "Mean level vs flood stage (m)",
    "gap_min": "Min level vs flood stage (m)", "gap_n": "Normalised gap to flood stage",
    "sd": "Within-day variability", "rng": "Within-day range (m)",
    "lag1": "Gap 1 day ago", "lag2": "Gap 2 days ago", "lag3": "Gap 3 days ago",
    "lag5": "Gap 5 days ago", "lag7": "Gap 7 days ago", "lag14": "Gap 14 days ago",
    "rm3": "3-day mean gap", "rm7": "7-day mean gap", "rm14": "14-day mean gap", "rm30": "30-day mean gap",
    "rmax7": "7-day peak gap", "rmax14": "14-day peak gap", "rmin7": "7-day minimum gap",
    "d1": "1-day change (m)", "d3": "3-day change (m)", "d7": "7-day change (m)", "acc": "Rise acceleration",
    "above7": "Days above flood stage (last 7)", "above30": "Days above flood stage (last 30)",
    "doy_sin": "Season (sin)", "doy_cos": "Season (cos)", "month": "Month", "monsoon": "Monsoon season (Jun-Oct)",
    "rain_cur": "Normal rainfall this month (mm)", "rain_prev": "Normal rainfall last month (mm)",
    "lat": "Latitude", "lon": "Longitude",
    "ext1": "Level if today's rise continues 1 more day", "ext3": "Level if 3-day trend continues",
    "reg_gap_n": "Other gauges: avg level vs flood stage", "reg_flood_frac": "Other gauges: share above flood stage",
    "reg_d3": "Other gauges: avg 3-day change", "reg_n": "Number of other active gauges",
}


# --------------------------------------------------------------------------- cleaning
def hampel_hourly(s: pd.Series) -> pd.Series:
    """Remove isolated sensor spikes / zero-glitches from an hourly series."""
    med = s.rolling(25, center=True, min_periods=5).median()
    dev = (s - med).abs()
    base = dev.rolling(24 * 30, min_periods=50, center=True).median().fillna(0.5)
    bad = dev > np.maximum(2.0, 6 * base)
    return s.mask(bad)


def daily_from_hourly(s: pd.Series) -> pd.DataFrame:
    s = hampel_hourly(s.resample("h").mean())
    g = s.resample("D")
    d = pd.DataFrame({"mx": g.max(), "mean": g.mean(), "mn": g.min(), "sd": g.std(), "n": g.count()})
    d.loc[d.n < 4, ["mx", "mean", "mn", "sd"]] = np.nan
    return d.drop(columns="n")


def segment_ids(d: pd.DataFrame) -> pd.Series:
    """Split a gauge series wherever the datum jumps or a long data gap occurs."""
    dm = d["mean"]
    before = dm.shift(1).rolling(14, min_periods=3).median()
    after = dm[::-1].rolling(14, min_periods=3).median()[::-1]
    step = dm.diff()  # only valid across consecutive days
    sb = dm.shift(1).rolling(7, min_periods=3).std()
    sa = dm[::-1].rolling(7, min_periods=3).std()[::-1]
    jump = (after - before).abs()
    cand = (step.abs() > BREAK_JUMP_M) & (jump > BREAK_JUMP_M) & (sb < 0.3 * jump) & (sa < 0.3 * jump)
    brk = pd.Series(False, index=d.index)
    last = None
    for t in d.index[cand.fillna(False)]:
        if last is None or (t - last).days > 14:
            brk[t] = True
        last = t
    valid = dm.dropna().index
    gap_start = pd.Series(False, index=d.index)
    if len(valid) > 1:
        gaps = pd.Series(valid[1:] - valid[:-1], index=valid[1:])
        gap_start[gaps[gaps > pd.Timedelta(days=20)].index] = True
    return (brk | gap_start).cumsum()


# --------------------------------------------------------------------------- features
def add_features(seg: pd.DataFrame, rain_by_month: dict, lat: float, lon: float) -> pd.DataFrame:
    """seg: continuous daily frame with columns mx, mean, mn, sd, thr, scale. Returns feature frame."""
    f = pd.DataFrame(index=seg.index)
    gmx = seg["mx"] - seg["thr"]
    f["gap"] = gmx
    f["gap_mean"] = seg["mean"] - seg["thr"]
    f["gap_min"] = seg["mn"] - seg["thr"]
    f["gap_n"] = gmx / seg["scale"]
    f["sd"] = seg["sd"]
    f["rng"] = seg["mx"] - seg["mn"]
    for k in (1, 2, 3, 5, 7, 14):
        f[f"lag{k}"] = gmx.shift(k)
    for k in (3, 7, 14, 30):
        f[f"rm{k}"] = gmx.rolling(k, min_periods=max(2, k // 3)).mean()
    f["rmax7"] = gmx.rolling(7, min_periods=3).max()
    f["rmax14"] = gmx.rolling(14, min_periods=5).max()
    f["rmin7"] = gmx.rolling(7, min_periods=3).min()
    f["d1"] = gmx - gmx.shift(1)
    f["d3"] = gmx - gmx.shift(3)
    f["d7"] = gmx - gmx.shift(7)
    f["acc"] = f["d1"] - (gmx.shift(1) - gmx.shift(2))
    ab = (gmx > 0).astype(float).where(gmx.notna())
    f["above7"] = ab.rolling(7, min_periods=3).sum()
    f["above30"] = ab.rolling(30, min_periods=10).sum()
    doy = seg.index.dayofyear.values
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    f["month"] = seg.index.month.values
    f["monsoon"] = seg.index.month.isin([6, 7, 8, 9, 10]).astype(int)
    f["rain_cur"] = [rain_by_month.get(m, np.nan) for m in seg.index.month]
    f["rain_prev"] = [rain_by_month.get((m - 2) % 12 + 1, np.nan) for m in seg.index.month]
    f["lat"], f["lon"] = lat, lon
    f["ext1"] = gmx + f["d1"]
    f["ext3"] = gmx + f["d3"]
    return f


def add_regional(data: pd.DataFrame) -> pd.DataFrame:
    """Network-wide context: what are the OTHER gauges doing on the same day? (upstream / monsoon signal)"""
    data = data.copy()
    g = data.groupby("date")
    cnt = g["gap"].transform("count")
    for src, dst, val in (("gap_n", "reg_gap_n", data["gap_n"]),
                          ("flood", "reg_flood_frac", (data["gap"] > 0).astype(float)),
                          ("d3", "reg_d3", data["d3"].fillna(0))):
        tot = val.groupby(data["date"]).transform("sum")
        data[dst] = ((tot - val) / (cnt - 1)).where(cnt > 1)
    data["reg_n"] = cnt - 1
    return data


def risk_band(p: float) -> tuple[str, str]:
    if p >= 0.75: return "SEVERE", "#d62828"
    if p >= 0.50: return "HIGH", "#f77f00"
    if p >= 0.25: return "WATCH", "#fcbf49"
    return "LOW", "#2a9d8f"


# --------------------------------------------------------------------------- Random Forest models
RF_PARAMS = dict(n_estimators=100, max_depth=12, min_samples_leaf=10, n_jobs=-1, random_state=42)


def new_classifier():
    """Flood yes/no. 'balanced_subsample' handles the fact that flood days are rare (~7 %)."""
    return RandomForestClassifier(**RF_PARAMS, class_weight="balanced_subsample")


def new_regressor():
    """Future water level (predicts the change vs. today)."""
    return RandomForestRegressor(**RF_PARAMS)


def explain(clf, row: pd.DataFrame, medians: pd.Series) -> pd.Series:
    """Why this score? Replace each feature by its typical (median) value, one at a time,
    and see how much the flood probability drops. Positive = this feature raises the risk."""
    X = pd.concat([row[FEATURES]] * len(FEATURES), ignore_index=True).astype(float)
    for i, f in enumerate(FEATURES):
        X.loc[i, f] = medians[f]
    base = clf.predict_proba(row[FEATURES])[0, 1]
    return pd.Series(base - clf.predict_proba(X)[:, 1], index=FEATURES)
