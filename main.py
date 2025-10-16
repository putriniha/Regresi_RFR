import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# =============================================
# Fungsi Load Data (dari file lokal)
# =============================================
def load_data():
    # path lokal
    local_train = r"D:\PUTRI\COOLYEAH\8~\BAB IV\adhel\data\data_train.csv"
    local_test = r"D:\PUTRI\COOLYEAH\8~\BAB IV\adhel\data\data_test.csv"
    
    # path di GitHub/Streamlit Cloud
    repo_train = os.path.join("data", "data_train.csv")
    repo_test = os.path.join("data", "data_test.csv")
    
    # cek apakah file lokal ada, kalau tidak, gunakan versi repo
    if os.path.exists(local_train):
        df_train = pd.read_csv(local_train)
        df_test = pd.read_csv(local_test)
        print("📂 Menggunakan data dari lokal")
    else:
        df_train = pd.read_csv(repo_train)
        df_test = pd.read_csv(repo_test)
        print("☁️ Menggunakan data dari GitHub/Streamlit Cloud")

    drop_cols = ['Pasar Rongtengah', 'Pasar Srimangunan', ' Pasar Rongtengah', ' Pasar Srimangunan']
    df_train = df_train.drop(columns=drop_cols, errors="ignore").rename(columns={'Rata-rata': 'Harga'})
    df_test  = df_test.drop(columns=drop_cols, errors="ignore").rename(columns={' Rata-rata': 'Harga'})
    
    # Pastikan kolom yang dibutuhkan ada
    if 'Tanggal' not in df_train.columns or 'Harga' not in df_train.columns:
        st.error("❌ Kolom 'Tanggal' dan 'Harga' harus ada di file CSV data_train.csv dan data_test.csv.")
        st.stop()
        
    
    # Ubah kolom tanggal ke datetime
    df_train['Tanggal'] = pd.to_datetime(df_train['Tanggal'])
    df_test['Tanggal'] = pd.to_datetime(df_test['Tanggal'])

    # Konversi kolom Harga menjadi numerik
    df_train['Harga'] = (
        df_train['Harga']
        .astype(str)
        .str.replace('[^0-9.-]', '', regex=True)
        .astype(float)
    )
    df_test['Harga'] = (
        df_test['Harga']
        .astype(str)
        .str.replace('[^0-9.-]', '', regex=True)
        .astype(float)
    )

    return df_train, df_test


# =============================================
# Fungsi Evaluasi Model
# =============================================
def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, rmse, r2


# =============================================
# Main App
# =============================================
def main():
    st.set_page_config(page_title="🌽 Dashboard Prediksi Harga Jagung", layout="wide")

    # ==================== STYLE ====================
    st.markdown("""
        <style>
            [data-testid="stAppViewContainer"] {
                background-color: #F6F0FF;
            }
            [data-testid="stHeader"] {
                background: rgba(250, 250, 250, 0);
            }
            .title {
                color: #6A0DAD;
                text-align: center;
                font-weight: bold;
                font-size: 32px;
                margin-bottom: 20px;
            }
            .block-container {
                padding-top: 1rem;
                padding-bottom: 0rem;
                padding-left: 2rem;
                padding-right: 2rem;
            }
            .dataframe {
                width: 100% !important;
                overflow-x: auto;
            }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("<h1 class='title'>📈 Prediksi Harga Jagung</h1>", unsafe_allow_html=True)

    # ==================== LOAD DATA ====================
    try:
        df_train, df_test = load_data()
    except Exception as e:
        st.error(f"❌ Gagal memuat data: {e}")
        return

    # ==================== LAYOUT ====================
    col1, col2 = st.columns([1.2, 3], gap="large")

    # ==================== SIDEBAR (KIRI) ====================
    with col1:
        st.markdown("### ⚙️ Pengaturan Model")
        regressor = st.selectbox(
            "Pilih Metode Prediksi:",
            ("Double Exponential Smoothing", "Random Forest Regression")
        )

        # Parameter Random Forest
        if regressor == "Random Forest Regression":
            st.markdown("#### 🔧 Parameter Random Forest")
            n_estimators = st.selectbox("n_estimators", [100, 200, 300], index=0)
            max_depth = st.selectbox("max_depth", [None, 5, 10, 20], index=0)
            min_samples_split = st.selectbox("min_samples_split", [2, 5, 10], index=0)
            min_samples_leaf = st.selectbox("min_samples_leaf", [1, 2, 4], index=0)
        else:
            st.info("Model Holt-Winters menggunakan parameter default (trend additive).")

    # ==================== KONTEN UTAMA (KANAN) ====================
    with col2:
        st.markdown("### 🔍 Data Latih & Uji")
        st.dataframe(df_train.head(), use_container_width=True)

        # ==================== MODEL 1 ====================
        # ==================== MODEL 1 ====================
        if regressor == "Double Exponential Smoothing":
            st.markdown("## ⚙️ Double Exponential Smoothing (Holt’s Linear Trend)")

            # =====================================================
            # 1. Training Model
            # =====================================================
            model = ExponentialSmoothing(df_train["Harga"], trend="add", seasonal=None)
            fit = model.fit(optimized=True)

            # =====================================================
            # 2. Prediksi pada Data Uji
            # =====================================================
            y_test = df_test["Harga"]
            y_pred = fit.forecast(len(df_test))

            df_pred = df_test.copy()
            df_pred["Prediksi_Harga"] = y_pred

            # =====================================================
            # 3. Evaluasi Model
            # =====================================================
            mae, mse, rmse, r2 = evaluate_model(y_test, y_pred)

            st.markdown("### 📊 Hasil Evaluasi Model")
            eval_df = pd.DataFrame({
                "MAE": [mae],
                "MSE": [mse],
                "RMSE": [rmse],
                "R²": [r2]
            })
            st.dataframe(eval_df.style.format(precision=4), use_container_width=True)

            # =====================================================
            # 4. Forecast 31 Hari ke Depan
            # =====================================================
            n_forecast = 31
            forecast = fit.forecast(n_forecast)

            last_date = df_train['Tanggal'].iloc[-1]
            future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=n_forecast)

            df_forecast = pd.DataFrame({
                "Tanggal": future_dates,
                "Prediksi_Harga": np.round(forecast, 0).astype(int)
            })

            st.markdown("### 🔮 Forecast 31 Hari ke Depan")
            st.dataframe(df_forecast.style.format({"Prediksi_Harga": "{:,.0f}"}), use_container_width=True)

            # =====================================================
            # 5. Visualisasi Prediksi pada Data Uji
            # =====================================================
            st.markdown("### 📈 Perbandingan Harga Aktual vs Prediksi (Data Uji)")
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(df_test["Tanggal"], y_test, label="Aktual", color="#6A0DAD", marker="o")
            ax.plot(df_test["Tanggal"], y_pred, label="Prediksi", color="#C080FF", linestyle="--")
            ax.set_title("Perbandingan Harga Aktual vs Prediksi — Double Exponential Smoothing", fontsize=13, color="#6A0DAD")
            ax.set_xlabel("Tanggal")
            ax.set_ylabel("Harga (Rp)")
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.6)
            st.pyplot(fig)

        # ==================== MODEL 2 ====================
        elif regressor == "Random Forest Regression":
            df_train["Time_Index"] = np.arange(len(df_train))
            df_test["Time_Index"] = np.arange(len(df_train), len(df_train) + len(df_test))

            rf = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=42
            )

            rf.fit(df_train[["Time_Index"]], df_train["Harga"])
            rf_pred = rf.predict(df_test[["Time_Index"]])

            y_test = df_test["Harga"]
            mae, mse, rmse, r2 = evaluate_model(y_test, rf_pred)

            # 🔹 Hasil Prediksi
            df_pred = df_test.copy()
            df_pred["Prediksi"] = rf_pred
            st.markdown("### 💰 Hasil Prediksi Harga")
            st.dataframe(df_pred[["Tanggal", "Harga", "Prediksi"]], use_container_width=True)

            # 🔹 Evaluasi
            st.markdown("### 📊 Hasil Evaluasi Model")
            eval_df = pd.DataFrame({
                "MAE": [mae],
                "MSE": [mse],
                "RMSE": [rmse],
                "R²": [r2]
            })
            st.dataframe(eval_df.style.format(precision=4), use_container_width=True)

            # 🔹 Visualisasi
            st.markdown("### 📈 Visualisasi Prediksi")
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(df_test["Tanggal"], y_test, label="Aktual", color="#6A0DAD", marker="o")
            ax.plot(df_test["Tanggal"], rf_pred, label="Prediksi Random Forest", color="#C080FF", linestyle="--")
            ax.set_title("Perbandingan Harga Aktual vs Prediksi — Random Forest", fontsize=13, color="#6A0DAD")
            ax.set_xlabel("Tanggal")
            ax.set_ylabel("Harga (Rp)")
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.6)
            st.pyplot(fig)


# ======================================================
if __name__ == "__main__":
    main()
