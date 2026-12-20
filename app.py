import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing

st.set_page_config(page_title="AAPL Forecasting", page_icon="📈", layout="wide")
st.title("AAPL Stock Price Forecasting with Holt-Winters")
st.caption("Forecasting harga penutupan bulanan saham Apple (2018–2025) dengan triple exponential smoothing.")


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


def mape(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return np.mean(np.abs((actual - pred) / actual)) * 100


# ---------- Data ----------
uploaded = st.sidebar.file_uploader("Upload CSV (Date, Close)", type="csv")
try:
    series = load_data(uploaded if uploaded else "aapl_monthly.csv")
except FileNotFoundError:
    st.error("File aapl_monthly.csv tidak ditemukan. Taruh di folder yang sama dengan app.py.")
    st.stop()

# ---------- Sidebar ----------
st.sidebar.header("Parameter model")
alpha = st.sidebar.slider("Alpha (level)", 0.01, 1.0, 0.05, 0.01)
beta = st.sidebar.slider("Beta (trend)", 0.01, 1.0, 0.10, 0.01)
gamma = st.sidebar.slider("Gamma (seasonal)", 0.01, 1.0, 0.10, 0.01)
trend = st.sidebar.selectbox("Trend", ["add", "mul"])
seasonal = st.sidebar.selectbox("Seasonal", ["add", "mul"])
test_size = st.sidebar.slider("Jumlah bulan untuk uji (test)", 6, 24, 12)
horizon = st.sidebar.slider("Forecast ke depan (bulan)", 3, 24, 12)

train, test = series.iloc[:-test_size], series.iloc[-test_size:]

# ---------- Holt-Winters ----------
def fit_hw(data):
    return ExponentialSmoothing(
        data, trend=trend, seasonal=seasonal, seasonal_periods=12
    ).fit(smoothing_level=alpha, smoothing_trend=beta, smoothing_seasonal=gamma)

model = fit_hw(train)
test_pred = model.forecast(test_size)
score = mape(test, test_pred)

full_model = fit_hw(series)
future = full_model.forecast(horizon)

tab1, tab2, tab3 = st.tabs(["Forecast", "Evaluasi", "Regresi"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("MAPE (data uji)", f"{score:.2f}%")
    c2.metric("Harga terakhir", f"${series.iloc[-1]:,.2f}")
    c3.metric(f"Prediksi {horizon} bulan lagi", f"${future.iloc[-1]:,.2f}")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(series.index, series, label="Aktual")
    ax.plot(future.index, future, "--", label="Forecast")
    ax.set_ylabel("Harga penutupan (USD)")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)

with tab2:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(train.index, train, label="Train")
    ax.plot(test.index, test, label="Test (aktual)")
    ax.plot(test.index, test_pred, "--", label="Prediksi")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    st.dataframe(
        pd.DataFrame({"Aktual": test, "Prediksi": test_pred.round(2)}).assign(
            **{"Error (%)": ((test - test_pred).abs() / test * 100).round(2)}
        )
    )

with tab3:
    st.write("Regresi linear harga terhadap waktu (indeks bulan).")
    X = sm.add_constant(np.arange(len(series)))
    ols = sm.OLS(series.values, X).fit()
    st.latex(rf"\hat{{Y}} = {ols.params[0]:.2f} + {ols.params[1]:.3f}\,t")
    st.write(f"R² = {ols.rsquared:.3f}")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(series.index, series, label="Aktual")
    ax.plot(series.index, ols.fittedvalues, "--", label="Regresi")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)

st.caption("Dibuat dengan Python, pandas, statsmodels, dan Streamlit.")
app
