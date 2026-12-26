"""
Simulator Pertumbuhan Pengguna Spotify (MAU) dengan Runge-Kutta Orde 4
Model: dP/dt = r P (1 - P/K)   (logistik).  Jalankan dengan:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.optimize import curve_fit      # hanya untuk tuning otomatis, bukan solver ODE

st.set_page_config(page_title="Simulasi RK4 Pengguna Spotify", layout="wide")


# ---------------------------------------------------------------- data
@st.cache_data
def muat_data(path="dataset.csv"):
    df = pd.read_csv(path)
    d = (df[df["series_id"] == "spotify-monthly-active-users"]
         .sort_values("period_end")[["period", "value"]].reset_index(drop=True))
    d["t"] = np.arange(len(d)) * 0.25                 # tahun sejak 2016Q4
    return d


# ---------------------------------------------------------------- model dan RK4 manual
def model_logistik(t, y, r, K):
    return [r * y[0] * (1 - y[0] / K)]


def rk4_solver(f, y0, t0, t_end, h, params):
    n = int(round((t_end - t0) / h))
    t = t0 + h * np.arange(n + 1)
    y = np.zeros((n + 1, len(y0)))
    y[0] = y0
    for i in range(n):
        ti, yi = t[i], y[i]
        k1 = np.array(f(ti, yi, *params))
        k2 = np.array(f(ti + h / 2, yi + h / 2 * k1, *params))
        k3 = np.array(f(ti + h / 2, yi + h / 2 * k2, *params))
        k4 = np.array(f(ti + h, yi + h * k3, *params))
        y[i + 1] = yi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


def euler_solver(f, y0, t0, t_end, h, params):
    n = int(round((t_end - t0) / h))
    t = t0 + h * np.arange(n + 1)
    y = np.zeros((n + 1, len(y0)))
    y[0] = y0
    for i in range(n):
        y[i + 1] = y[i] + h * np.array(f(t[i], y[i], *params))
    return t, y


def rmse_data(r, K, h, d):
    t, y = rk4_solver(model_logistik, [d["value"].iloc[0]], 0.0, d["t"].iloc[-1], h, (r, K))
    return float(np.sqrt(np.mean((np.interp(d["t"], t, y[:, 0]) - d["value"]) ** 2)))


@st.cache_data
def tuning_otomatis(path="dataset.csv"):
    d = muat_data(path)
    P0, T_END = float(d["value"].iloc[0]), float(d["t"].iloc[-1])

    def model(t, r, K):
        ts, y = rk4_solver(model_logistik, [P0], 0.0, T_END, 0.25, (r, K))
        return np.interp(t, ts, y[:, 0])

    (r, K), _ = curve_fit(model, d["t"].to_numpy(), d["value"].to_numpy(), p0=[0.3, 1100],
                          bounds=([0.01, d["value"].iloc[-1]], [5.0, 1e5]))
    return float(r), float(K)


# ---------------------------------------------------------------- tampilan
d = muat_data()
P0 = float(d["value"].iloc[0])
T_DATA = float(d["t"].iloc[-1])
r_opt, K_opt = tuning_otomatis()

st.title("Simulator Pertumbuhan Pengguna Spotify")
st.caption("Model logistik dP/dt = rP(1 - P/K) diselesaikan dengan Runge-Kutta orde 4 (ditulis manual), "
           "dibandingkan dengan data MAU Spotify dari laporan SEC.")

if "r" not in st.session_state:
    st.session_state["r"] = round(r_opt, 3)
    st.session_state["K"] = int(round(K_opt))

def pakai_tuning():
    st.session_state["r"] = round(r_opt, 3)
    st.session_state["K"] = int(round(K_opt))

with st.sidebar:
    st.header("Parameter")
    r = st.slider("Laju pertumbuhan r (per tahun)", 0.05, 0.80, step=0.005, key="r", format="%.3f")
    K = st.slider("Kapasitas maksimum K (juta pengguna)", 700, 3000, step=10, key="K")
    st.button("Pakai hasil tuning otomatis", on_click=pakai_tuning)
    h = st.slider("Step size h (tahun)", 0.05, 1.0, 0.25, step=0.05)
    t_end = st.slider("Durasi simulasi (tahun sejak 2016Q4)", 10, 25, 15)
    tampil_euler = st.checkbox("Bandingkan dengan Euler", value=False)

t_rk, y_rk = rk4_solver(model_logistik, [P0], 0.0, t_end, h, (r, K))
P_rk = y_rk[:, 0]
P_di_data = np.interp(d["t"], t_rk, P_rk)
rmse = float(np.sqrt(np.mean((P_di_data - d["value"]) ** 2)))
mape = float(np.mean(np.abs(P_di_data - d["value"]) / d["value"]) * 100)

c1, c2, c3, c4 = st.columns(4)
c1.metric("RMSE terhadap data", f"{rmse:.2f} juta")
c2.metric("MAPE", f"{mape:.2f} %")
c3.metric("Waktu penggandaan awal", f"{np.log(2) / r:.1f} tahun")
c4.metric(f"MAU simulasi pada t = {t_end}", f"{P_rk[-1]:.0f} juta")

fig, ax = plt.subplots(figsize=(10, 5.2))
ax.scatter(d["t"], d["value"], color="blue", label="Data asli (SEC)", zorder=3)
ax.plot(t_rk, P_rk, "r-", lw=2, label=f"Simulasi RK4 (r = {r:.3f}, K = {K})")
if tampil_euler:
    t_e, y_e = euler_solver(model_logistik, [P0], 0.0, t_end, h, (r, K))
    ax.plot(t_e, y_e[:, 0], "g--", lw=1.3, label="Euler")
ax.axhline(K, color="gray", ls="--", lw=1, label="Kapasitas K")
if t_end > T_DATA:
    ax.axvline(T_DATA, color="black", ls=":", lw=1)
    ax.text(T_DATA + 0.1, ax.get_ylim()[0] + 30, "proyeksi", fontsize=9)
ax.set_xlabel("Waktu (tahun sejak 2016Q4)")
ax.set_ylabel("MAU (juta pengguna)")
ax.set_title("Pertumbuhan MAU Spotify: data vs simulasi")
ax.grid(True)
ax.legend(loc="lower right")
st.pyplot(fig)

st.markdown(
    f"Hasil tuning otomatis (`curve_fit` dengan RK4): **r = {r_opt:.3f}**, **K = {K_opt:.0f} juta**, "
    f"RMSE {rmse_data(r_opt, K_opt, 0.25, d):.2f} juta. Kondisi awal P(0) = {P0:.0f} juta (data kuartal pertama, 2016Q4). "
    "Bagian di kanan garis putus-putus adalah proyeksi model, bukan data."
)
with st.expander("Lihat data"):
    st.dataframe(d.rename(columns={"period": "Kuartal", "value": "MAU (juta)", "t": "t (tahun)"}), width="stretch")
