import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import math
import time
import pandas as pd # Dodane dla tabeli

# --- USTAWIENIA STRONY ---
st.set_page_config(page_title="Falcon 9 Digital Twin", layout="wide")

if "simulation_run" not in st.session_state:
    st.session_state.simulation_run = False

def reset_simulation():
    st.session_state.simulation_run = False
    st.rerun()

st.title("Staellite Launch System: Digital Twin Mission")

# --- PANEL BOCZNY ---
st.sidebar.header("opcje")
if st.sidebar.button(" Resetuj symulacje", on_click=reset_simulation):
    st.success("Pamięć wyczyszczona")

st.sidebar.header("Geometria i Ładunek Rakiety")
diameter = st.sidebar.number_input("Średnica rakiety (m)", value=3.7, step=0.1)
height_s1 = st.sidebar.number_input("Wysokość 1. stopnia (m)", value=41.2, step=1.0)
mass_payload = st.sidebar.number_input("Masa ładunku / Satelity (kg)", value=15000.0, step=500.0)

st.sidebar.header("Parametry S1")
thrust_s1 = st.sidebar.number_input("Ciąg S1 (N)", value=7607000.0, step=100000.0)
isp_s1 = st.sidebar.number_input("Impuls właściwy S1 (s)", value=282.0, step=5.0)
mass_s1_prop = st.sidebar.number_input("Masa paliwa S1 (kg)", value=395700.0, step=5000.0)
mass_reserve = st.sidebar.number_input("Rezerwa paliwa S1 (kg)", value=20000.0, step=1000.0)

st.sidebar.header("Parametry S2")
thrust_s2 = st.sidebar.number_input("Ciąg S2 (N)", value=981000.0, step=10000.0)
isp_s2 = st.sidebar.number_input("Impuls właściwy S2 (s)", value=348.0, step=5.0)
mass_s2_prop = st.sidebar.number_input("Masa paliwa S2 (kg)", value=92670.0, step=2000.0)
mass_fairing = st.sidebar.number_input("Masa owiewek ładunku (kg)", value=1700.0, step=100.0)

# --- MATEMATYCZNY MODEL FIZYCZNY 2-DOF ---
g_const = 6.674e-11        
m_earth = 5.972e24         
r_earth = 6371000          
g0 = 9.80665               
cross_area = np.pi * (diameter / 2)**2
mass_s1_dry = 20000.0 + (height_s1 * 150.0) 
mass_s2_dry = 4000.0         

if st.sidebar.button("URUCHOM SYMULACJĘ"):
    st.session_state.simulation_run = True

if st.session_state.simulation_run:
    # --- INICJALIZACJA ---
    dt = 0.5  
    t, alt, downrange, v_y = 0.0, 0.0, 0.0, 0.0
    v_x = 408.0
    
    
    current_mass = (mass_s1_dry + mass_s1_prop + mass_s2_dry + mass_s2_prop + mass_fairing + mass_payload)
    
    mass_flow_s1 = thrust_s1 / (isp_s1 * g0)
    burn_s1 = (mass_s1_prop - mass_reserve) / mass_flow_s1
    mass_flow_s2 = thrust_s2 / (isp_s2 * g0)
    burn_s2 = mass_s2_prop / mass_flow_s2

    m_t, m_alt, m_downrange, m_vx, m_vy, m_v_total, m_mass, m_events = [], [], [], [], [], [], [], []

    # FAZA 1
    for _ in range(int(burn_s1 / dt)):
        g_local = (g_const * m_earth) / (r_earth + alt)**2
        rho = 1.225 * np.exp(-alt / 8500) if alt < 100000 else 0.0
        v_total = math.sqrt(v_x**2 + v_y**2)
        drag = 0.5 * rho * (v_total**2) * 0.3 * cross_area
        theta = math.radians(90.0) if t < 12.0 else math.radians(90.0 - (90.0 - 35.0) * ((t - 12.0) / (burn_s1 - 12.0)))
        accel_x = (thrust_s1 * math.cos(theta) - drag * (v_x/v_total if v_total > 0 else math.cos(theta))) / current_mass
        accel_y = (thrust_s1 * math.sin(theta) - drag * (v_y/v_total if v_total > 0 else math.sin(theta))) / current_mass - g_local
        v_x += accel_x * dt; v_y += accel_y * dt; downrange += v_x * dt; alt += v_y * dt
        current_mass -= mass_flow_s1 * dt; t += dt
        m_t.append(t); m_alt.append(alt/1000.0); m_downrange.append(downrange/1000.0); m_vx.append(v_x); m_vy.append(v_y); m_v_total.append(v_total); m_mass.append(current_mass); m_events.append("🛫 Start S1")

    # SEPARACJA
    current_mass -= (mass_s1_dry + mass_reserve)
    t_start_s2 = t
    fairing_dropped = False

    # FAZA 2
    for _ in range(int(burn_s2 / dt)):
        g_local = (g_const * m_earth) / (r_earth + alt)**2
        rho = 1.225 * np.exp(-alt / 8500) if alt < 100000 else 0.0
        v_total = math.sqrt(v_x**2 + v_y**2)
        drag = 0.5 * rho * (v_total**2) * 0.3 * cross_area
        if alt > 100000.0 and not fairing_dropped:
            current_mass -= mass_fairing; fairing_dropped = True
        theta = math.radians(35.0 - (35.0 - 0.0) * ((t - t_start_s2) / burn_s2))
        accel_x = (thrust_s2 * math.cos(theta) - drag * (v_x/v_total if v_total > 0 else math.cos(theta))) / current_mass
        accel_y = (thrust_s2 * math.sin(theta) - drag * (v_y/v_total if v_total > 0 else math.sin(theta))) / current_mass - g_local
        v_x += accel_x * dt; v_y += accel_y * dt; downrange += v_x * dt; alt += v_y * dt
        current_mass -= mass_flow_s2 * dt; t += dt
        m_t.append(t); m_alt.append(alt/1000.0); m_downrange.append(downrange/1000.0); m_vx.append(v_x); m_vy.append(v_y); m_v_total.append(v_total); m_mass.append(current_mass); m_events.append("🛰️ S2 Active")

    # FAZA 3
    while v_y > 0 and alt > 0:
        g_local = (g_const * m_earth) / (r_earth + alt)**2
        rho = 1.225 * np.exp(-alt / 8500) if alt < 100000 else 0.0
        v_total = math.sqrt(v_x**2 + v_y**2)
        drag = 0.5 * rho * (v_total**2) * 0.3 * cross_area
        accel_x = (-drag * (v_x/v_total if v_total > 0 else 1)) / current_mass
        accel_y = (-drag * (v_y/v_total if v_total > 0 else 1)) / current_mass - g_local
        v_x += accel_x * dt; v_y += accel_y * dt; downrange += v_x * dt; alt += v_y * dt; t += dt
        m_t.append(t); m_alt.append(alt/1000.0); m_downrange.append(downrange/1000.0); m_vx.append(v_x); m_vy.append(v_y); m_v_total.append(v_total); m_mass.append(current_mass); m_events.append("🌌 Coasting")

    # --- WIZUALIZACJA ---
    st.subheader("Wizualizacja lotu")
    status_text = st.empty()
    plot_placeholder = st.empty()
    step_visual = 15
    for i in range(0, len(m_t), step_visual):
        status_text.markdown(f"**Status:** `{m_events[i]}` | **Czas:** {m_t[i]:.1f} s")
        fig_live, ax_live = plt.subplots(figsize=(10, 4))
        ax_live.plot(m_downrange[:i], m_alt[:i], color='dodgerblue', lw=2)
        ax_live.scatter(m_downrange[i], m_alt[i], color='red', s=80)
        ax_live.set_xlabel("Odległość pozioma [km]")
        ax_live.set_ylabel("Wysokość [km]")
        ax_live.set_xlim(0, max(m_downrange) * 1.1)
        ax_live.set_ylim(0, max(m_alt) * 1.1)
        plot_placeholder.pyplot(fig_live)
        plt.close(fig_live)
        time.sleep(0.01)

    # --- WYNIKI ---
    st.subheader("📊 Panel telemetryczny")
    if max(m_alt) >= 160.0 and m_vx[-1] >= 7300.0:
        st.success("SUKCES ORBITALNY!")
    else:
        st.error("KATASTROFA")
# --- NOWA SEKCJA: WYKRESY TELEMETRYCZNE ---
    st.subheader("Analiza wykresów telemetrycznych")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        fig1, ax1 = plt.subplots()
        ax1.plot(m_t, m_vx, color='green')
        ax1.set_title("Prędkość Pozioma (Vx)")
        ax1.set_xlabel("Czas misji [s]")
        ax1.set_ylabel("Prędkość [m/s]")
        st.pyplot(fig1)
        
    with col2:
        fig2, ax2 = plt.subplots()
        ax2.plot(m_t, m_mass, color='crimson')
        ax2.set_title("Zmiana Masy Rakiety")
        ax2.set_xlabel("Czas misji [s]")
        ax1.set_ylabel("Masa całkowita [kg]")
        st.pyplot(fig2)
        
    with col3:
        fig3, ax3 = plt.subplots()
        ax3.plot(m_downrange, m_alt, color='blue')
        ax3.set_title("Trajektoria Lotu")
        ax3.set_xlabel("Odległość pozioma (km)")
        ax1.set_ylabel("Wysokość [km]")
        st.pyplot(fig3)

 
    # --- TABELA DANYCH ---
    st.subheader("Dane Telemetryczne")
    df = pd.DataFrame({"Czas (s)": m_t, "Wysokość (km)": m_alt, "Masa (kg)": m_mass, "Vx (m/s)": m_vx})
    st.dataframe(df)
    st.download_button("Pobierz dane CSV", df.to_csv(index=False), "wyniki_lotu.csv")