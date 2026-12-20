import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing

GREEN, CYAN, AMBER, RED = "#00ff88", "#4dd0e1", "#ffb74d", "#ff5252"

st.set_page_config(page_title="AAPL Forecasting", page_icon="📈", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'JetBrains Mono', monospace; }
.block-container { padding-top: 2rem; max-width: 1200px; }
.hero { padding: 1.4rem 1.6rem; border: 1px solid #1f3a2e; border-radius: 14px;
  background: radial-gradient(circle at 0% 0%, #0f2a20 0%, #0a0e0d 60%); margin-bottom: 1.2rem; }
.hero h1 { margin: 0; font-size: 2rem; font-weight: 800; color: #e6fff4; }
.hero h1 span { color: #00ff88; }
.hero p { margin: .4rem 0 0; color: #8fb8a6; font-size: .9rem; }
.tag { display:inline-block; padding:2px 10px; margin:8px 6px 0 0; border:1px solid #1f3a2e;
  border-radius:999px; font-size:.72rem; color:#00ff88; background:#0d1f18; }
.kpi { border:1px solid #1f3a2e; border-radius:12px; padding:14px 16px; background:#0d1612; }
.kpi .label { color:#8fb8a6; font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; }
.kpi .value { font-size:1.6rem; font-weight:800; color:#e6fff4; margin-top:2px; }
.kpi .sub { font-size:.8rem; margin-top:2px; }
.up { color:#00ff88; } .down { color:#ff5252; } .neutral { color:#8fb8a6; }
button[data-baseweb="tab"] { font-weight:600; }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
  <h1>AAPL <span>Stock Forecasting</span></h1>
  <p>Prediksi harga penutupan bulanan saham Apple dengan Holt-Winters (triple exponential smoothing).</p>
  <span class="tag">Python</span><span class="tag">statsmodels</span>
  <span class="tag">Holt-Winters</span><span class="tag">MAPE</span><span class="tag">Regression</span>
</div>
""",
    unsafe_allow_html=True,
)


def kpi(col, label, value, sub="", cls="neutral"):
    col.markdown(
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub {cls}">{sub}</div></div>',
        unsafe_allow_html=True,
    )


@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    cols = {c.lower(): c for c in df.columns}
    date_col = cols.get("date", df.columns[0])
    close_col = cols.get("close", df.columns[1])
    df = df[[date_col, close_col]].copy()
    df.columns = ["Date", "Close"]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.dropna().sort_values("Date").set_index("Date")
    df.index = pd.DatetimeIndex(df.index).to_period("M").to_timestamp()
    return df["Close"].asfreq("MS").interpolate()


def mape(a, p):
    a, p = np.asarray(a), np.asarray(p)
    return np.mean(np.abs((a - p) / a)) * 100


def base_layout(fig, height=440):
    fig.update_layout(
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="JetBrains Mono, monospace", color="#cfe9dd"),
        margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.08, x=0),
        xaxis=dict(gridcolor="#16261f"),
        yaxis=dict(gridcolor="#16261f", title="USD"),
    )
    return fig


# ---------- Data ----------
uploaded = st.sidebar.file_uploader("Upload CSV (Date, Close)", type="csv")
try:
    series = load_data(uploaded if uploaded else "aapl_monthly.csv")
except FileNotFoundError:
    st.error("File aapl_monthly.csv tidak ditemukan. Taruh di folder yang sama dengan app.py.")
    st.stop()

# ---------- Sidebar ----------
st.sidebar.header("⚙️ Parameter model")
alpha = st.sidebar.slider("Alpha (level)", 0.01, 1.0, 0.05, 0.01)
beta = st.sidebar.slider("Beta (trend)", 0.01, 1.0, 0.10, 0.01)
gamma = st.sidebar.slider("Gamma (seasonal)", 0.01, 1.0, 0.10, 0.01)
trend = st.sidebar.selectbox("Trend", ["add", "mul"])
seasonal = st.sidebar.selectbox("Seasonal", ["add", "mul"])
test_size = st.sidebar.slider("Bulan untuk data uji", 6, 24, 12)
horizon = st.sidebar.slider("Forecast ke depan (bulan)", 3, 24, 12)
show_band = st.sidebar.toggle("Tampilkan interval perkiraan", value=True)


def fit_hw(data):
    return ExponentialSmoothing(
        data, trend=trend, seasonal=seasonal, seasonal_periods=12
    ).fit(smoothing_level=alpha, smoothing_trend=beta, smoothing_seasonal=gamma)


train, test = series.iloc[:-test_size], series.iloc[-test_size:]
model = fit_hw(train)
test_pred = model.forecast(test_size)
score = mape(test, test_pred)
rmse = float(np.sqrt(np.mean((test.values - test_pred.values) ** 2)))
mae = float(np.mean(np.abs(test.values - test_pred.values)))

full_model = fit_hw(series)
future = full_model.forecast(horizon)
resid_std = float(np.std(series.values - full_model.fittedvalues.values))
steps = np.arange(1, horizon + 1)
band = 1.96 * resid_std * np.sqrt(steps)

last = float(series.iloc[-1])
change = (float(future.iloc[-1]) / last - 1) * 100
quality = "Sangat akurat" if score < 10 else "Cukup akurat" if score < 20 else "Kurang akurat"
qcls = "up" if score < 10 else "neutral" if score < 20 else "down"

# ---------- KPI ----------
c1, c2, c3, c4 = st.columns(4)
kpi(c1, "Harga terakhir", f"${last:,.2f}", series.index[-1].strftime("%b %Y"))
kpi(c2, "MAPE (data uji)", f"{score:.2f}%", quality, qcls)
kpi(c3, f"Prediksi +{horizon} bulan", f"${future.iloc[-1]:,.2f}",
    f"{change:+.1f}% dari sekarang", "up" if change >= 0 else "down")
kpi(c4, "Periode data", f"{len(series)} bulan",
    f"{series.index[0].strftime('%b %Y')} – {series.index[-1].strftime('%b %Y')}")
st.write("")

tab1, tab2, tab3, tab4 = st.tabs(["📈 Forecast", "🎯 Evaluasi", "📐 Regresi", "🗂️ Data"])

with tab1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series, name="Aktual",
                             line=dict(color=CYAN, width=2.2)))
    if show_band:
        fig.add_trace(go.Scatter(
            x=list(future.index) + list(future.index[::-1]),
            y=list(future + band) + list((future - band)[::-1]),
            fill="toself", fillcolor="rgba(0,255,136,0.12)",
            line=dict(color="rgba(0,0,0,0)"), name="Interval ±1,96σ (perkiraan)",
            hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=future.index, y=future, name="Forecast",
                             line=dict(color=GREEN, width=2.6, dash="dash")))
    st.plotly_chart(base_layout(fig, 480), width='stretch')
    st.download_button(
        "⬇️ Download hasil forecast (CSV)",
        pd.DataFrame({"Date": future.index, "Forecast": future.round(2).values}).to_csv(index=False),
        file_name="aapl_forecast.csv", mime="text/csv")

with tab2:
    m1, m2, m3 = st.columns(3)
    kpi(m1, "MAPE", f"{score:.2f}%")
    kpi(m2, "RMSE", f"${rmse:,.2f}")
    kpi(m3, "MAE", f"${mae:,.2f}")
    st.write("")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=train.index, y=train, name="Train", line=dict(color="#5b7a6c")))
    fig.add_trace(go.Scatter(x=test.index, y=test, name="Test (aktual)", line=dict(color=CYAN, width=2.4)))
    fig.add_trace(go.Scatter(x=test.index, y=test_pred, name="Prediksi",
                             line=dict(color=AMBER, width=2.4, dash="dash")))
    st.plotly_chart(base_layout(fig, 400), width='stretch')
    err = pd.DataFrame({
        "Aktual": test.round(2),
        "Prediksi": test_pred.round(2),
        "Error (%)": ((test - test_pred).abs() / test * 100).round(2),
    })
    st.dataframe(err, width='stretch')

with tab3:
    X = sm.add_constant(np.arange(len(series)))
    ols = sm.OLS(series.values, X).fit()
    st.write("Regresi linear harga terhadap waktu (indeks bulan, t = 0 di bulan pertama).")
    st.latex(rf"\hat{{Y}} = {ols.params[0]:.2f} + {ols.params[1]:.3f}\,t")
    r1, r2 = st.columns(2)
    kpi(r1, "R²", f"{ols.rsquared:.3f}")
    kpi(r2, "Kenaikan rata-rata", f"${ols.params[1]:.2f}/bulan")
    st.write("")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series, name="Aktual", line=dict(color=CYAN)))
    fig.add_trace(go.Scatter(x=series.index, y=ols.fittedvalues, name="Regresi",
                             line=dict(color=GREEN, dash="dash")))
    st.plotly_chart(base_layout(fig, 400), width='stretch')

with tab4:
    st.dataframe(series.rename("Close").round(2).to_frame(), width='stretch', height=380)

st.caption("Dibuat dengan Python, pandas, statsmodels, Plotly, dan Streamlit. Bukan saran investasi.")
