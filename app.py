import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from flood_core import FEATURES, HORIZONS, NICE, add_features, explain, risk_band

ART = Path(__file__).parent / "artifacts"
st.set_page_config(page_title="Bihar Flood Sentinel", page_icon="🌊", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text()}</style>", unsafe_allow_html=True)

# ------------------------------------------------------------------ data
if not (ART / "flood_models.joblib").exists():
    st.error("Models not trained yet. Run `python train_model.py` once, then restart the app.")
    st.stop()


@st.cache_resource
def load_bundle():
    return joblib.load(ART / "flood_models.joblib")

@st.cache_data
def load_all():
    d = pd.read_parquet(ART / "daily_features.parquet"); d["date"] = pd.to_datetime(d["date"])
    t = pd.read_parquet(ART / "test_predictions.parquet"); t["date"] = pd.to_datetime(t["date"])
    return dict(
        d=d, t=t, met=json.load(open(ART / "metrics.json")), imp=pd.read_csv(ART / "feature_importance.csv", index_col=0),
        seg=pd.read_csv(ART / "segments.csv"), st=pd.read_csv(ART / "stations.csv", index_col=0),
        rmon=pd.read_csv(ART / "rain_district_monthly.csv", index_col=0), rann=pd.read_csv(ART / "rain_annual.csv"),
        rheavy=pd.read_csv(ART / "rain_heavy_days.csv"), rst=pd.read_csv(ART / "rain_stations.csv"))

B, A = load_bundle(), load_all()
D, MET = A["d"], A["met"]["metrics"]

def score(p, h):  # map probability so that the tuned alert threshold = 50 %
    th = B["models"][h]["threshold"]
    return float(0.5 * p / th if p < th else 0.5 + 0.5 * (p - th) / (1 - th))

def predict(X):
    out = {}
    for h in HORIZONS:
        m = B["models"][h]
        out[h] = (m["clf"].predict_proba(X[FEATURES])[:, 1], X["gap"].values + m["reg"].predict(X[FEATURES]))
    return out

def contributions(row, h):
    return explain(B["models"][h]["clf"], row, B["medians"])

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 🌊 Flood Sentinel")
    stations = sorted(D.station.unique())
    station = st.selectbox("River gauge station", stations, index=stations.index("Baisi_1") if "Baisi_1" in stations else 0)
    sd = D[D.station == station]
    dmin, dmax = sd.date.min().date(), sd.date.max().date()
    default = sd[sd.date.dt.month.isin([7, 8, 9])].date.max() if (sd.date.dt.month.isin([7, 8, 9])).any() else sd.date.max()
    day = st.date_input("Forecast issued on", value=default.date(), min_value=dmin, max_value=dmax)
    horizon = st.radio("Focus horizon", list(HORIZONS), format_func=lambda h: f"+{h} day{'s' if h > 1 else ''}", horizontal=True)
    st.divider()
    st.caption(f"Training data: {A['met']['date_min']} → {A['met']['date_max']}  \n{A['met']['stations']} gauges · {A['met']['segments']} clean segments · {A['met']['rows']:,} gauge-days")
    st.caption("Models: Random Forest classifier (flood yes/no) + regressor (future level).")

cand = sd[sd.date <= pd.Timestamp(day)].sort_values("date")
if cand.empty or (pd.Timestamp(day) - cand.date.iloc[-1]).days > 5:
    st.warning("No clean gauge reading near that date for this station. Pick another date."); st.stop()
row = cand.tail(1).reset_index(drop=True); R = row.iloc[0]; seg_id = R.segment; thr = R.thr
res = predict(row)

st.markdown(f"""<div class="hero"><h1>🌊 Bihar Flood Sentinel</h1>
<p>AI-driven 1–3 day flood forecasting from river-gauge telemetry · <b>{station}</b> ({R.district.title()}) · issued {R.date:%d %b %Y}</p></div>""", unsafe_allow_html=True)

tabs = st.tabs(["📡 Forecast", "🗺️ Risk map", "🧪 What-if simulator", "📊 Model performance", "🌧️ Rainfall insights", "ℹ️ Method & data"])

# ------------------------------------------------------------------ TAB 1 forecast
with tabs[0]:
    c0, c1, c2, c3 = st.columns([1.15, 1, 1, 1])
    p1 = score(res[horizon][0][0], horizon); lab, col = risk_band(p1)
    with c0:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=p1 * 100, number={"suffix": "%", "font": {"size": 40}},
            title={"text": f"Flood risk score · +{horizon}d", "font": {"size": 15}},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": col, "thickness": .35},
                   "steps": [{"range": [0, 25], "color": "#d8f0ec"}, {"range": [25, 50], "color": "#fdf0c9"},
                             {"range": [50, 75], "color": "#fde0bd"}, {"range": [75, 100], "color": "#f8c9c9"}],
                   "threshold": {"line": {"color": "#08365a", "width": 3}, "value": 50}}))
        fig.update_layout(height=240, margin=dict(l=20, r=20, t=50, b=0), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    for hh, cc in zip(HORIZONS, (c1, c2, c3)):
        s = score(res[hh][0][0], hh); l, k = risk_band(s); lvl = thr + res[hh][1][0]
        with cc:
            st.markdown(f"""<div class="card"><h4>+{hh} day{'s' if hh > 1 else ''} · {(R.date + pd.Timedelta(days=hh)):%d %b}</h4>
            <div class="big" style="color:{k}">{s*100:.0f}%</div><span class="pill" style="background:{k}">{l}</span>
            <div class="sub">Expected peak level <b>{lvl:.2f} m</b><br>{abs(res[hh][1][0]):.2f} m {'above' if res[hh][1][0] > 0 else 'below'} flood stage</div></div>""", unsafe_allow_html=True)

    pw = B["models"]["w7"]["clf"].predict_proba(row[FEATURES])[0, 1]; sw = score(pw, "w7"); lw, kw = risk_band(sw); mw = MET["w7"]
    st.markdown(f"""<div class="card" style="margin-top:14px;border-left:6px solid {kw}"><h4>7-day early warning · any flood day before {(R.date + pd.Timedelta(days=7)):%d %b}</h4>
    <span class="big" style="color:{kw}">{sw*100:.0f}%</span> &nbsp;<span class="pill" style="background:{kw}">{lw}</span>
    <div class="sub">Tuned for early detection: on the 2025–26 hold-out it caught {mw['recall']*100:.0f}% of flood windows (F1 {mw['f1']:.2f} vs {mw['baseline_f1']:.2f} for the naive rule)
    and {mw['onset_recall']*100:.0f}% of floods that had not yet started.</div></div>""", unsafe_allow_html=True)
    st.markdown("&nbsp;")
    left, right = st.columns([1.6, 1])
    with left:
        hist = sd[(sd.date <= R.date) & (sd.date > R.date - pd.Timedelta(days=60))]
        fig = go.Figure()
        fig.add_hrect(y0=thr, y1=max(hist.mx.max(), thr + res[3][1][0], thr) + 1, fillcolor="#f8c9c9", opacity=.35, line_width=0)
        fig.add_trace(go.Scatter(x=hist.date, y=hist.mx, mode="lines", name="Observed daily max", line=dict(color="#0b6e99", width=3), fill="tozeroy", fillcolor="rgba(11,110,153,.08)"))
        fx = [R.date] + [R.date + pd.Timedelta(days=h) for h in HORIZONS]; fy = [R.mx] + [thr + res[h][1][0] for h in HORIZONS]
        fig.add_trace(go.Scatter(x=fx, y=fy, mode="lines+markers", name="AI forecast", line=dict(color="#f77f00", width=3, dash="dot"),
                                 marker=dict(size=11, symbol="diamond", color=[risk_band(score(res[h][0][0], h))[1] for h in (1,) + HORIZONS])))
        fig.add_hline(y=thr, line_dash="dash", line_color="#d62828", annotation_text=f"Flood stage {thr:.2f} m", annotation_position="top left")
        lo = min(hist.mx.min(), min(fy)); hi = max(hist.mx.max(), max(fy), thr)
        fig.update_yaxes(range=[lo - 0.3 * (hi - lo + .5), hi + 0.3 * (hi - lo + .5)], title="Water level (m)")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), title="Last 60 days and 3-day outlook", legend=dict(orientation="h", y=1.12),
                          plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    with right:
        cn = contributions(row, horizon); top = cn.reindex(cn.abs().sort_values(ascending=False).index[:8])[::-1]
        fig = go.Figure(go.Bar(x=top.values, y=[NICE[i] for i in top.index], orientation="h",
                               marker_color=["#d62828" if v > 0 else "#2a9d8f" for v in top.values]))
        fig.update_layout(height=380, title=f"Why this score? (+{horizon}d)", margin=dict(l=10, r=10, t=40, b=10),
                          xaxis_title="← lowers risk | raises risk →", plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    st.markdown(f"""<div class="note"><b>Read me:</b> the score is scaled so <b>50%</b> equals the model's tuned alert threshold. "Flood stage" is
    derived from this gauge's own history (90th-percentile level of the current calibration period) because the dataset contains no official danger levels.</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ TAB 2 map
with tabs[1]:
    day_rows = D[(D.date <= R.date) & (D.date > R.date - pd.Timedelta(days=3))].sort_values("date").groupby("segment").tail(1).reset_index(drop=True)
    ph = predict(day_rows)[horizon]
    day_rows["score"] = [score(p, horizon) * 100 for p in ph[0]]; day_rows["pred_level"] = day_rows.thr + ph[1]
    day_rows["risk"] = [risk_band(s / 100)[0] for s in day_rows.score]
    day_rows["size"] = 14 + day_rows.score / 4
    st.subheader(f"Network risk on {R.date:%d %b %Y} · +{horizon} day outlook")
    cmap = {"LOW": "#2a9d8f", "WATCH": "#fcbf49", "HIGH": "#f77f00", "SEVERE": "#d62828"}
    fig = px.scatter_map(day_rows, lat="lat", lon="lon", color="risk", size="size", color_discrete_map=cmap, size_max=26, zoom=6.4,
                         hover_name="station", hover_data={"district": True, "score": ":.0f", "pred_level": ":.2f", "size": False, "lat": False, "lon": False, "risk": False},
                         map_style="carto-positron", category_orders={"risk": ["LOW", "WATCH", "HIGH", "SEVERE"]})
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.02))
    st.plotly_chart(fig, width="stretch")
    show = day_rows[["station", "district", "date", "score", "risk", "pred_level", "thr"]].sort_values("score", ascending=False)
    show.columns = ["Station", "District", "Latest reading", "Risk %", "Level", "Expected peak (m)", "Flood stage (m)"]
    st.dataframe(show.style.format({"Risk %": "{:.0f}", "Expected peak (m)": "{:.2f}", "Flood stage (m)": "{:.2f}"}).background_gradient(subset=["Risk %"], cmap="YlOrRd"),
                 width="stretch", hide_index=True)

# ------------------------------------------------------------------ TAB 3 what-if
with tabs[2]:
    st.subheader("What if the river keeps rising?")
    st.caption("Add a synthetic surge (e.g. heavy upstream rain) to the last few days of this gauge and watch the forecast react.")
    a, b = st.columns(2)
    rise = a.slider("Extra rise reached today (m)", 0.0, 5.0, 1.0, 0.25)
    ndays = b.slider("Built up over the last … days", 1, 7, 3)
    sfull = sd[(sd.segment == seg_id) & (sd.date <= R.date)].set_index("date").asfreq("D")
    sfull = sfull.assign(sdv=sfull["sd"])
    base = sfull[["mx", "mean", "mn", "sd", "thr", "scale"]].copy()
    base["thr"] = base["thr"].ffill(); base["scale"] = base["scale"].ffill()
    mod = base.copy()
    ramp = np.zeros(len(mod)); ramp[-ndays:] = np.linspace(rise / ndays, rise, ndays)
    for c in ("mx", "mean", "mn"):
        mod[c] = mod[c] + ramp
    rb = dict(zip(sfull.month.dropna().astype(int), sfull.rain_cur.dropna()))
    f2 = add_features(mod, rb, R.lat, R.lon).iloc[[-1]].copy()
    for c in ("reg_gap_n", "reg_flood_frac", "reg_d3", "reg_n"):
        f2[c] = R[c]
    f2["gap_n"] = (mod["mx"].iloc[-1] - mod["thr"].iloc[-1]) / mod["scale"].iloc[-1]
    r2 = predict(f2)
    rows = []
    for h in HORIZONS:
        rows += [dict(h=f"+{h}d", kind="Observed", s=score(res[h][0][0], h) * 100), dict(h=f"+{h}d", kind="With surge", s=score(r2[h][0][0], h) * 100)]
    fig = px.bar(pd.DataFrame(rows), x="h", y="s", color="kind", barmode="group", color_discrete_map={"Observed": "#0b6e99", "With surge": "#f77f00"},
                 labels={"s": "Flood risk score (%)", "h": "Lead time"})
    fig.add_hline(y=50, line_dash="dash", line_color="#d62828", annotation_text="alert threshold")
    fig.update_layout(height=380, plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", yaxis_range=[0, 100], margin=dict(t=20))
    k1, k2 = st.columns([1.4, 1])
    k1.plotly_chart(fig, width="stretch")
    with k2:
        for h in HORIZONS:
            s0, s1 = score(res[h][0][0], h) * 100, score(r2[h][0][0], h) * 100
            st.markdown(f"""<div class="kpi" style="margin-bottom:10px"><span>+{h} day · expected peak</span><b>{thr + r2[h][1][0]:.2f} m</b>
            &nbsp;<small>({s0:.0f}% → {s1:.0f}%)</small></div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ TAB 4 performance
with tabs[3]:
    m = MET[str(horizon)]
    st.subheader(f"Hold-out test · {A['met']['test_start']} → {A['met']['date_max']} (never seen in training) · +{horizon} day")
    cols = st.columns(5)
    for c, (k, v) in zip(cols, [("Accuracy", m["accuracy"]), ("Balanced acc.", m["balanced_accuracy"]), ("ROC-AUC", m["roc_auc"]), ("F1 (flood)", m["f1"]), ("Recall", m["recall"])]):
        c.markdown(f'<div class="kpi"><span>{k}</span><b>{v*100:.1f}%</b></div>', unsafe_allow_html=True)
    st.markdown("&nbsp;")
    g1, g2, g3 = st.columns(3)
    tt = A["t"][A["t"].h == horizon]
    fpr, tpr, _ = roc_curve(tt.y, tt.p); pr, rc, _ = precision_recall_curve(tt.y, tt.p)
    f = go.Figure(go.Scatter(x=fpr, y=tpr, fill="tozeroy", line=dict(color="#0b6e99", width=3), name="ROC")); f.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="grey"))
    f.update_layout(title=f"ROC curve (AUC {m['roc_auc']:.3f})", height=330, xaxis_title="False-positive rate", yaxis_title="True-positive rate", plot_bgcolor="white", margin=dict(t=40)); g1.plotly_chart(f, width="stretch")
    f = go.Figure(go.Scatter(x=rc, y=pr, fill="tozeroy", line=dict(color="#19a7a1", width=3)))
    f.update_layout(title=f"Precision–recall (AP {m['pr_auc']:.3f})", height=330, xaxis_title="Recall", yaxis_title="Precision", plot_bgcolor="white", margin=dict(t=40)); g2.plotly_chart(f, width="stretch")
    cm = np.array(m["confusion"])
    f = px.imshow(cm, text_auto=True, x=["Pred. no flood", "Pred. flood"], y=["No flood", "Flood"], color_continuous_scale="Blues", aspect="auto")
    f.update_layout(title="Confusion matrix", height=330, coloraxis_showscale=False, margin=dict(t=40)); g3.plotly_chart(f, width="stretch")

    st.markdown("##### Model vs. naive “tomorrow = today” baseline")
    tbl = pd.DataFrame([{"Lead time": f"+{h}d", "Model accuracy": MET[str(h)]["accuracy"], "Baseline accuracy": MET[str(h)]["baseline_accuracy"],
                         "Model F1": MET[str(h)]["f1"], "Baseline F1": MET[str(h)]["baseline_f1"], "ROC-AUC": MET[str(h)]["roc_auc"],
                         "Level MAE (m)": MET[str(h)]["reg_mae_m"], "Baseline MAE (m)": MET[str(h)]["reg_baseline_mae_m"], "Level R²": MET[str(h)]["reg_r2"]} for h in HORIZONS])
    st.dataframe(tbl.style.format({c: "{:.3f}" for c in tbl.columns[1:]}), width="stretch", hide_index=True)
    w = MET["w7"]
    st.caption(f"7-day early-warning model (any flood day in next 7): accuracy {w['accuracy']:.3f} · recall {w['recall']:.3f} · F1 {w['f1']:.3f} (naive {w['baseline_f1']:.3f}) · ROC-AUC {w['roc_auc']:.3f} · onset recall {w['onset_recall']:.2f} (naive 0.00)")
    aucs = [MET[str(h)]["roc_auc"] for h in HORIZONS]
    st.markdown(f"""<div class="note"><b>Honest reading:</b> floods in this dataset last several days, so a naive persistence rule already scores very high accuracy.
    Compare the model with it in the table above: the model adds probability scores, level forecasts and explanations, and its edge is in <i>ranking</i> risk (ROC-AUC {min(aucs):.2f}–{max(aucs):.2f}).
    Flood <u>onset</u> (river still below stage today) is genuinely hard without upstream rainfall – the dataset has no rainfall for the same period as the gauges.</div>""", unsafe_allow_html=True)
    imp = A["imp"][str(horizon)].sort_values().tail(12)
    f = go.Figure(go.Bar(x=imp.values, y=[NICE[i] for i in imp.index], orientation="h", marker_color="#0b6e99"))
    f.update_layout(title="What the model relies on (feature importance)", height=400, plot_bgcolor="white", margin=dict(t=40))
    st.plotly_chart(f, width="stretch")

# ------------------------------------------------------------------ TAB 5 rainfall
with tabs[4]:
    st.subheader("Bihar rainfall climatology (1991–2023 gauge records)")
    rm = A["rmon"]; rm.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    f = px.imshow(rm.fillna(0), color_continuous_scale="Blues", aspect="auto", labels=dict(color="mm / month"))
    f.update_layout(height=620, title="Average monthly rainfall by district (mm)", margin=dict(t=40)); st.plotly_chart(f, width="stretch")
    c1, c2 = st.columns(2)
    ra = A["rann"]; ra = ra[ra.year < 2023]
    f = px.bar(ra, x="year", y="mm_per_station", color_discrete_sequence=["#19a7a1"], labels={"mm_per_station": "mm / station"})
    f.update_layout(title="Recorded rainfall per station by year", plot_bgcolor="white", height=360, margin=dict(t=40)); c1.plotly_chart(f, width="stretch")
    hv = A["rheavy"].groupby("district").heavy_days.sum().sort_values().tail(12)
    f = go.Figure(go.Bar(x=hv.values, y=[i.title() for i in hv.index], orientation="h", marker_color="#0b6e99"))
    f.update_layout(title="Very-heavy-rain days (≥64.5 mm), all years", plot_bgcolor="white", height=360, margin=dict(t=40)); c2.plotly_chart(f, width="stretch")
    f = px.scatter_map(A["rst"], lat="lat", lon="lon", size="mean_daily", color="mean_daily", color_continuous_scale="Blues", size_max=18, zoom=6.2,
                       hover_name="station", hover_data=["district"], map_style="carto-positron")
    f.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0)); st.plotly_chart(f, width="stretch")

# ------------------------------------------------------------------ TAB 6 about
with tabs[5]:
    s = A["seg"]
    st.markdown(f"""
### How it works
1. **Cleaning** – 717 k hourly gauge readings → spike/zero-glitch removal (rolling-median Hampel filter) → daily max/mean/min. Datum resets and sensor re-calibrations are detected automatically and each gauge is split into consistent *segments*; flat dam/weir gauges and the 2022 placeholder regime (~12–14 m everywhere) are discarded.
2. **Flood definition** – the dataset contains no official danger levels, so *flood stage* = max(90th percentile of a segment's daily-max level, median + 0.5 m). A flood day is a day whose max level exceeds it.
3. **Features (33)** – level vs flood stage, lags, rolling means/peaks, rate & acceleration of rise, trend extrapolation, season, monsoon flag, climatological rainfall of the nearest 3 rain gauges, and what the *other* gauges in the network are doing today (upstream / regional signal).
4. **Models** – Random Forest classifiers for +1/+2/+3 day flood occurrence (alert threshold tuned on a validation year) and Random Forest regressors predicting the *change* in level. Strictly chronological split: train ≤ 2023, validate 2024, **test 2025 → 2026**. Final deployed models are re-fit on all data.
5. **Explainability** – per-forecast feature effects (each input is swapped for its typical value and the drop in flood probability is shown) in the *Forecast* tab.

### Limitations
- Rainfall records (129 stations) end in March 2023, while usable gauge data runs 2022–2026, so **observed rainfall cannot be used as a predictor**; only rainfall climatology enters the model.
- Station names differ between the rainfall and water-level files, so rain and gauges are matched geographically (nearest stations), as the dataset README advises.
- Only {A['met']['stations']} gauges / {A['met']['segments']} segments are usable – treat results as a research prototype, **not an official warning system**.
""")
    st.markdown("##### Cleaned gauge segments used"); st.dataframe(s, width="stretch", hide_index=True)
