import html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Palet warna terminal (maksimal 3 warna untuk chart)
ACCENT = "#00e676"
ACTUAL = "#cfd8d3"
MUTED_LINE = "#566960"
BAND_FILL = "rgba(0, 230, 118, 0.08)"

BG_MAIN = "#0a0d0c"
BG_SURFACE = "#101513"
BORDER = "#1e2a24"
GRID = "#19241f"
TEXT_PRIMARY = "#e4ede8"
TEXT_MUTED = "#7f948a"

st.set_page_config(
    page_title="AAPL Forecasting",
    page_icon=":material/show_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {{
  --bg: {BG_MAIN};
  --surface: {BG_SURFACE};
  --border: {BORDER};
  --grid: {GRID};
  --text: {TEXT_PRIMARY};
  --muted: {TEXT_MUTED};
  --accent: {ACCENT};
  --danger: #e57373;
}}

html, body, [class*="css"], .stApp {{
  font-family: 'JetBrains Mono', monospace;
  color: var(--text);
}}

.stApp {{
  background-color: var(--bg);
}}

header[data-testid="stHeader"] {{
  background-color: var(--bg);
}}

.block-container,
[data-testid="stMainBlockContainer"] {{
  padding-top: 4.5rem !important;
  padding-bottom: 2.5rem;
  max-width: 1120px;
}}

/* Header */
.app-header {{
  padding-top: 0.25rem;
  padding-bottom: 1.25rem;
  margin-bottom: 1.5rem;
  border-bottom: 1px solid var(--border);
}}

.app-path {{
  font-size: 0.72rem;
  line-height: 1.4;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 0 0 0.5rem;
}}

.app-path .slash {{
  color: var(--accent);
}}

.app-header h1 {{
  margin: 0;
  font-size: 1.75rem;
  font-weight: 700;
  line-height: 1.25;
  color: var(--text);
  letter-spacing: -0.02em;
}}

.app-header p {{
  margin: 0.45rem 0 0;
  font-size: 0.88rem;
  line-height: 1.55;
  color: var(--muted);
  max-width: 68ch;
}}

.meta-line {{
  margin-top: 0.85rem;
  font-size: 0.74rem;
  color: var(--muted);
}}

.meta-line span {{
  color: var(--text);
}}

/* KPI grid */
.kpi-grid {{
  display: grid;
  gap: 0.85rem;
  margin-bottom: 1.25rem;
}}

.kpi-grid-4 {{
  grid-template-columns: repeat(4, minmax(0, 1fr));
}}

.kpi-grid-3 {{
  grid-template-columns: repeat(3, minmax(0, 1fr));
}}

.kpi-grid-2 {{
  grid-template-columns: repeat(2, minmax(0, 1fr));
}}

.kpi-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.95rem 1.05rem;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  min-width: 0;
}}

.kpi-label {{
  font-size: 0.7rem;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--muted);
  margin-bottom: 0.45rem;
}}

.kpi-value {{
  font-size: 1.45rem;
  font-weight: 700;
  line-height: 1.2;
  color: var(--text);
  font-variant-numeric: tabular-nums;
  word-break: break-word;
}}

.kpi-sub {{
  font-size: 0.76rem;
  margin-top: 0.35rem;
  line-height: 1.35;
}}

.up {{ color: var(--accent); }}
.down {{ color: var(--danger); }}
.neutral {{ color: var(--muted); }}

/* Tabs */
div[data-baseweb="tab-list"] {{
  gap: 1.25rem;
  border-bottom: 1px solid var(--border);
}}

button[data-baseweb="tab"] {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.84rem;
  font-weight: 500;
  color: var(--muted);
  padding: 0.65rem 0.1rem;
  background: transparent;
}}

button[data-baseweb="tab"][aria-selected="true"] {{
  color: var(--accent);
}}

div[data-baseweb="tab-highlight"] {{
  background-color: var(--accent);
  height: 2px;
}}

/* Chart container spacing */
.chart-caption {{
  font-size: 0.78rem;
  color: var(--muted);
  margin: 0 0 0.75rem;
}}

/* Sidebar */
section[data-testid="stSidebar"] {{
  background-color: var(--surface);
  border-right: 1px solid var(--border);
}}

.sidebar-section-title {{
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  margin: 0.2rem 0 0.5rem;
}}

.sidebar-file-note {{
  font-size: 0.72rem;
  color: var(--muted);
  margin: -0.35rem 0 0.5rem;
  word-break: break-all;
}}

.sidebar-file-note strong {{
  color: var(--accent);
  font-weight: 500;
}}

/* Download button */
div[data-testid="stDownloadButton"] > button {{
  background-color: var(--surface);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.8rem;
  padding: 0.45rem 0.9rem;
}}

div[data-testid="stDownloadButton"] > button:hover {{
  border-color: var(--accent);
  color: var(--accent);
}}

/* Formula block */
.formula-box {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 2px solid var(--accent);
  border-radius: 6px;
  padding: 0.9rem 1.1rem;
  margin-bottom: 1rem;
}}

.formula-note {{
  font-size: 0.78rem;
  color: var(--muted);
  margin: 0;
}}

/* About section */
.about-section {{
  margin-top: 2.25rem;
  padding-top: 1.5rem;
  border-top: 1px solid var(--border);
}}

.about-title {{
  font-size: 0.95rem;
  font-weight: 700;
  color: var(--text);
  margin: 0 0 0.9rem;
}}

.about-grid {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.85rem;
}}

.about-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.95rem 1.05rem;
}}

.about-card h3 {{
  margin: 0 0 0.35rem;
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--accent);
}}

.about-card p {{
  margin: 0;
  font-size: 0.8rem;
  line-height: 1.6;
  color: var(--muted);
}}

.about-card code {{
  color: var(--text);
  background: #161d1a;
  padding: 1px 5px;
  border-radius: 3px;
  font-size: 0.76rem;
}}

/* Footer */
.app-footer {{
  margin-top: 2rem;
  padding-top: 1rem;
  border-top: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.75rem;
  font-size: 0.75rem;
  color: var(--muted);
}}

.footer-links {{
  display: flex;
  gap: 1.1rem;
}}

.footer-links a {{
  color: var(--text);
  text-decoration: none;
  border-bottom: 1px solid var(--border);
  padding-bottom: 1px;
}}

.footer-links a:hover {{
  color: var(--accent);
  border-bottom-color: var(--accent);
}}

/* Dataframe subtle border */
div[data-testid="stDataFrame"] {{
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow: hidden;
}}

/* Responsive */
@media (max-width: 900px) {{
  .block-container,
  [data-testid="stMainBlockContainer"] {{
    padding-top: 4.5rem !important;
    padding-left: 1rem;
    padding-right: 1rem;
  }}
  .kpi-grid-4 {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}
  .about-grid {{
    grid-template-columns: 1fr;
  }}
  .app-header h1 {{
    font-size: 1.45rem;
  }}
  .kpi-value {{
    font-size: 1.25rem;
  }}
}}

@media (max-width: 520px) {{
  .kpi-grid-4,
  .kpi-grid-3,
  .kpi-grid-2 {{
    grid-template-columns: 1fr;
  }}
  .app-footer {{
    flex-direction: column;
    align-items: flex-start;
  }}
}}
</style>
""",
    unsafe_allow_html=True,
)


def render_kpi_grid(items, cols=4):
    cards = []
    for item in items:
        label = html.escape(str(item["label"]))
        value = html.escape(str(item["value"]))
        sub = html.escape(str(item.get("sub", "")))
        cls = item.get("cls", "neutral")
        sub_html = f'<div class="kpi-sub {cls}">{sub}</div>' if sub else ""
        cards.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f"{sub_html}"
            f"</div>"
        )
    st.markdown(
        f'<div class="kpi-grid kpi-grid-{cols}">{"".join(cards)}</div>',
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
        font=dict(family="JetBrains Mono, monospace", size=11, color=TEXT_MUTED),
        margin=dict(l=8, r=12, t=34, b=8),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=BG_SURFACE,
            bordercolor=BORDER,
            font=dict(family="JetBrains Mono, monospace", size=11, color=TEXT_PRIMARY),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11, color=TEXT_PRIMARY),
            itemclick="toggleothers",
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor=GRID,
            griddash="dot",
            gridwidth=1,
            linecolor=BORDER,
            showline=True,
            ticks="outside",
            tickcolor=BORDER,
            ticklen=4,
            zeroline=False,
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=GRID,
            griddash="dot",
            gridwidth=1,
            linecolor=BORDER,
            showline=True,
            tickprefix="$",
            ticks="outside",
            tickcolor=BORDER,
            ticklen=4,
            zeroline=False,
        ),
    )
    return fig


# ---------- Header ----------
st.markdown(
    """
<div class="app-header">
  <div class="app-path">aapl <span class="slash">/</span> holt-winters</div>
  <h1>AAPL Stock Forecasting</h1>
  <p>Peramalan harga penutupan bulanan saham Apple menggunakan Holt-Winters (triple exponential smoothing).</p>
  <div class="meta-line">
    <span>statsmodels</span> &middot; Holt-Winters &middot; MAPE &middot; Regresi linear
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
st.sidebar.markdown(
    '<div class="sidebar-section-title">Sumber data</div>',
    unsafe_allow_html=True,
)
uploaded = st.sidebar.file_uploader("Upload CSV (Date, Close)", type="csv")
active_source = uploaded.name if uploaded else "aapl_monthly.csv"
st.sidebar.markdown(
    f'<div class="sidebar-file-note">Aktif: <strong>{html.escape(active_source)}</strong></div>',
    unsafe_allow_html=True,
)

try:
    series = load_data(uploaded if uploaded else "aapl_monthly.csv")
except FileNotFoundError:
    st.error("File aapl_monthly.csv tidak ditemukan. Taruh di folder yang sama dengan app.py.")
    st.stop()

st.sidebar.divider()
st.sidebar.markdown(
    '<div class="sidebar-section-title">Parameter model</div>',
    unsafe_allow_html=True,
)
alpha = st.sidebar.slider("Alpha (level)", 0.01, 1.0, 0.05, 0.01)
beta = st.sidebar.slider("Beta (trend)", 0.01, 1.0, 0.10, 0.01)
gamma = st.sidebar.slider("Gamma (seasonal)", 0.01, 1.0, 0.10, 0.01)
trend = st.sidebar.selectbox("Trend", ["add", "mul"])
seasonal = st.sidebar.selectbox("Seasonal", ["add", "mul"])

st.sidebar.divider()
st.sidebar.markdown(
    '<div class="sidebar-section-title">Evaluasi dan proyeksi</div>',
    unsafe_allow_html=True,
)
test_size = st.sidebar.slider("Bulan untuk data uji", 6, 24, 12)
horizon = st.sidebar.slider("Forecast ke depan (bulan)", 3, 24, 12)
show_band = st.sidebar.toggle("Tampilkan interval perkiraan", value=True)


# ---------- Modeling (logika tidak diubah) ----------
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
render_kpi_grid(
    [
        {
            "label": "Harga terakhir",
            "value": f"${last:,.2f}",
            "sub": series.index[-1].strftime("%b %Y"),
            "cls": "neutral",
        },
        {
            "label": "MAPE (data uji)",
            "value": f"{score:.2f}%",
            "sub": quality,
            "cls": qcls,
        },
        {
            "label": f"Prediksi +{horizon} bulan",
            "value": f"${future.iloc[-1]:,.2f}",
            "sub": f"{change:+.1f}% dari sekarang",
            "cls": "up" if change >= 0 else "down",
        },
        {
            "label": "Periode data",
            "value": f"{len(series)} bulan",
            "sub": f"{series.index[0].strftime('%b %Y')} - {series.index[-1].strftime('%b %Y')}",
            "cls": "neutral",
        },
    ],
    cols=4,
)

# ---------- Tabs ----------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        ":material/show_chart: Forecast",
        ":material/target: Evaluasi",
        ":material/trending_up: Regresi",
        ":material/table_chart: Data",
    ]
)

with tab1:
    st.markdown(
        '<p class="chart-caption">Harga penutupan historis dan proyeksi ke depan dengan model penuh.</p>',
        unsafe_allow_html=True,
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=series,
            name="Aktual",
            line=dict(color=ACTUAL, width=1.6),
            hovertemplate="$%{y:,.2f}<extra></extra>",
        )
    )
    if show_band:
        fig.add_trace(
            go.Scatter(
                x=list(future.index) + list(future.index[::-1]),
                y=list(future + band) + list((future - band)[::-1]),
                fill="toself",
                fillcolor=BAND_FILL,
                line=dict(color="rgba(0,0,0,0)", width=0),
                name="Interval +/-1,96 sigma",
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=future.index,
            y=future,
            name="Forecast",
            line=dict(color=ACCENT, width=1.8, dash="dash"),
            hovertemplate="$%{y:,.2f}<extra></extra>",
        )
    )
    st.plotly_chart(base_layout(fig, 440), width="stretch")
    st.download_button(
        "Unduh hasil forecast (CSV)",
        pd.DataFrame({"Date": future.index, "Forecast": future.round(2).values}).to_csv(index=False),
        file_name="aapl_forecast.csv",
        mime="text/csv",
        icon=":material/download:",
    )

with tab2:
    st.markdown(
        f'<p class="chart-caption">Pengujian akurasi pada {test_size} bulan terakhir yang dipisahkan dari data latih.</p>',
        unsafe_allow_html=True,
    )
    render_kpi_grid(
        [
            {"label": "MAPE", "value": f"{score:.2f}%"},
            {"label": "RMSE", "value": f"${rmse:,.2f}"},
            {"label": "MAE", "value": f"${mae:,.2f}"},
        ],
        cols=3,
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=train.index,
            y=train,
            name="Train",
            line=dict(color=MUTED_LINE, width=1.4),
            hovertemplate="$%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test.index,
            y=test,
            name="Test (aktual)",
            line=dict(color=ACTUAL, width=1.8),
            hovertemplate="$%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test.index,
            y=test_pred,
            name="Prediksi",
            line=dict(color=ACCENT, width=1.8, dash="dash"),
            hovertemplate="$%{y:,.2f}<extra></extra>",
        )
    )
    st.plotly_chart(base_layout(fig, 380), width="stretch")
    err = pd.DataFrame(
        {
            "Aktual": test.round(2),
            "Prediksi": test_pred.round(2),
            "Error (%)": ((test - test_pred).abs() / test * 100).round(2),
        }
    )
    st.dataframe(
        err,
        width="stretch",
        column_config={
            "Aktual": st.column_config.NumberColumn("Aktual", format="$%.2f"),
            "Prediksi": st.column_config.NumberColumn("Prediksi", format="$%.2f"),
            "Error (%)": st.column_config.NumberColumn("Error (%)", format="%.2f%%"),
        },
    )

with tab3:
    X = sm.add_constant(np.arange(len(series)))
    ols = sm.OLS(series.values, X).fit()
    st.markdown(
        '<div class="formula-box">'
        '<p class="formula-note">Regresi linear harga terhadap waktu (indeks bulan, t = 0 di bulan pertama).</p>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.latex(rf"\hat{{Y}} = {ols.params[0]:.2f} + {ols.params[1]:.3f}\,t")
    render_kpi_grid(
        [
            {"label": "R-squared", "value": f"{ols.rsquared:.3f}"},
            {"label": "Kenaikan rata-rata", "value": f"${ols.params[1]:.2f}/bulan"},
        ],
        cols=2,
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=series,
            name="Aktual",
            line=dict(color=ACTUAL, width=1.6),
            hovertemplate="$%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=ols.fittedvalues,
            name="Regresi",
            line=dict(color=ACCENT, width=1.8, dash="dash"),
            hovertemplate="$%{y:,.2f}<extra></extra>",
        )
    )
    st.plotly_chart(base_layout(fig, 380), width="stretch")

with tab4:
    st.markdown(
        '<p class="chart-caption">Deret harga penutupan bulanan setelah penyesuaian frekuensi awal bulan dan interpolasi.</p>',
        unsafe_allow_html=True,
    )
    st.dataframe(
        series.rename("Close").round(2).to_frame(),
        width="stretch",
        height=380,
        column_config={
            "Close": st.column_config.NumberColumn("Close", format="$%.2f"),
        },
    )

# ---------- Tentang project ----------
st.markdown(
    """
<div class="about-section">
  <div class="about-title">Tentang project</div>
  <div class="about-grid">
    <div class="about-card">
      <h3>Tujuan</h3>
      <p>Menyediakan antarmuka sederhana untuk mempelajari dan menguji peramalan harga penutupan bulanan saham Apple dengan parameter yang bisa diatur langsung.</p>
    </div>
    <div class="about-card">
      <h3>Data</h3>
      <p>Menggunakan harga penutupan bulanan AAPL dari file <code>aapl_monthly.csv</code> atau file CSV lain yang diunggah dengan kolom Date dan Close.</p>
    </div>
    <div class="about-card">
      <h3>Metode</h3>
      <p>Holt-Winters (triple exponential smoothing) dengan periode musiman 12 bulan untuk proyeksi, evaluasi MAPE/RMSE/MAE pada data uji, dan regresi linear OLS untuk tren jangka panjang.</p>
    </div>
    <div class="about-card">
      <h3>Keterbatasan</h3>
      <p>Model statistik ini hanya mengandalkan pola historis harga dan tidak memperhitungkan berita, laporan keuangan, atau kondisi makroekonomi. Hasilnya bukan saran investasi.</p>
    </div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------- Footer ----------
st.markdown(
    """
<div class="app-footer">
  <div>Dibuat dengan Python, pandas, statsmodels, Plotly, dan Streamlit.</div>
  <div class="footer-links">
    <a href="https://github.com/username/aapl-stock-forecasting" target="_blank" rel="noopener noreferrer">GitHub</a>
    <a href="https://linkedin.com/in/username" target="_blank" rel="noopener noreferrer">LinkedIn</a>
  </div>
</div>
""",
    unsafe_allow_html=True,
)
