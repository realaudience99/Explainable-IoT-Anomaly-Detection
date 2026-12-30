import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scripts.explainer import IoTAnomalyExplainer

st.set_page_config(
    page_title="IoT Güvenlik Asistanı | XAI-IDS",
    page_icon="🛡️",
    layout="wide"
)

# Yeşil tonlu modern kart ve vurgu stilleri
st.markdown("""
<style>
    .source-badge {
        background-color: #064E3B;
        border-left: 5px solid #10B981;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 16px;
        color: #ECFDF5;
        font-size: 15px;
    }
    .stMetric {
        background-color: #0D2118;
        border: 1px solid #14532D;
        padding: 14px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

THRESHOLD_PATH = "config/threshold.json"

# Teknik ağ özelliklerini herkesin anlayacağı Türkçeye çeviren sözlük
FEATURE_LABELS = {
    "syn_flag_number": "Bağlantı İsteği Yoğunluğu (SYN)",
    "ack_flag_number": "Onay Paketi Yoğunluğu (ACK)",
    "fin_flag_number": "Bağlantı Sonlandırma Sayısı (FIN)",
    "rst_flag_number": "Ani Bağlantı Kesme Sayısı (RST)",
    "psh_flag_number": "Anlık Veri İletim Bayrağı (PSH)",
    "ece_flag_number": "Ağ Tıkanıklık Uyarısı (ECE)",
    "cwr_flag_number": "Tıkanıklık Azaltma Sinyali (CWR)",
    "HTTP": "Web Trafiği (HTTP)",
    "HTTPS": "Şifreli Web Trafiği (HTTPS)",
    "DNS": "Alan Adı Sorgusu (DNS)",
    "SSH": "Uzaktan Erişim Trafiği (SSH)",
    "UDP": "Hızlı Akış Protokolü (UDP)",
    "TCP": "Standart Bağlantı Protokolü (TCP)",
    "Rate": "Saniyedeki Paket Gönderim Hızı",
    "Srate": "Giden Paket Hızı",
    "Drate": "Gelen Paket Hızı",
    "IAT": "Paketler Arası Bekleme Süresi",
    "Header_Length": "Paket Başlık Boyutu",
    "Protocol Type": "İletişim Protokolü Türü",
    "Time_To_Live": "Paket Yaşam Süresi (TTL)",
    "Tot sum": "Toplam Trafik Hacmi",
    "Tot size": "Toplam Paket Boyutu",
    "AVG": "Ortalama Paket Boyutu",
    "Std": "Paket Boyutu Dalgalanması",
    "Variance": "Trafik Değişkenliği",
    "Number": "Penceredeki Toplam Paket Sayısı",
    "Weight": "Gelen/Giden Trafik Dengesi",
    "Min": "En Küçük Paket Boyutu",
    "Max": "En Büyük Paket Boyutu"
}


def humanize_feature(name):
    return FEATURE_LABELS.get(name, name)


@st.cache_resource
def load_explainer():
    return IoTAnomalyExplainer()


@st.cache_data
def load_metrics():
    with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_local_test_files():
    if not os.path.exists("datas"):
        return []
    return sorted([
        f for f in os.listdir("datas")
        if f.endswith(".csv") and "benign" not in f.lower()
    ])


def load_sample_dataframe(uploaded_file, selected_local_file, sample_size):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, nrows=sample_size)
        source_label = f"Yüklenen Dosya: **{uploaded_file.name}**"
    elif selected_local_file:
        df = pd.read_csv(os.path.join("datas", selected_local_file), nrows=sample_size)
        source_label = f"Varsayılan Test Veri Seti (`datas/`): **{selected_local_file}**"
    else:
        return None, None

    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return df, source_label


# --- ÜST BAŞLIK VE SADE ÖZET ---
st.title("🛡️ Akıllı IoT Güvenlik ve Tehdit Analiz Paneli")
st.markdown(
    "Bu sistem, IoT cihazlarının normal ağ davranışını öğrenerek **daha önce hiç görülmemiş siber saldırıları** "
    "anlık tespit eder ve alarmın **neden üretildiğini** sade bir dille açıklar."
)

explainer = load_explainer()
metrics = load_metrics()

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric(
    "Saldırı Yakalama Başarısı",
    f"%{metrics['f1_score'] * 100:.2f}",
    help="Modelin saldırıları doğru yakalama dengesi (F1-Skoru)."
)
m2.metric(
    "Genel Ayırt Etme Gücü",
    f"%{metrics['roc_auc'] * 100:.2f}",
    help="Normal trafik ile saldırıyı birbirinden ayırma başarısı (ROC-AUC)."
)
m3.metric(
    "Yanlış Alarm Oranı",
    f"%{metrics['false_positive_rate'] * 100:.2f}",
    help="Normal trafiğe yanlışlıkla saldırı deme oranı (FPR). Ne kadar düşükse o kadar güvenilirdir."
)
m4.metric(
    "Tek Bağlantı Analiz Hızı",
    f"{metrics['latency_ms_per_flow']:.5f} ms",
    help="Bir ağ akışının kontrol edilme süresi (milisaniye)."
)
m5.metric(
    "Yapay Zekâ Boyutu",
    f"{metrics['model_size_kb']} KB",
    help="Düşük kaynaklı IoT ağ geçitlerinde (Edge) çalışabilmesi için gereken depolama alanı."
)

st.divider()

# --- SOL MENÜ: VERİ KAYNAĞI SEÇİMİ ---
st.sidebar.header("📂 Veri Kaynağı ve Analiz")
uploaded_file = st.sidebar.file_uploader(
    "Kendi Ağ Trafiği Dosyanızı Yükleyin (CSV)",
    type=["csv"],
    help="Dosya yüklemezseniz aşağıdaki hazır test dosyalarından biri kullanılır."
)

local_files = get_local_test_files()
selected_local_file = None

if uploaded_file is None:
    if local_files:
        selected_local_file = st.sidebar.selectbox(
            "Hazır Test Dosyası Seçin (`datas/`):",
            options=local_files
        )
        st.sidebar.caption(f"Şu an seçili kaynak: `{selected_local_file}`")
    else:
        st.sidebar.warning("`datas/` klasöründe hazır test CSV bulunamadı.")
else:
    st.sidebar.success(f"Yüklenen dosya aktif: `{uploaded_file.name}`")

sample_size = st.sidebar.slider(
    "İncelenecek Ağ Bağlantısı Sayısı",
    min_value=50,
    max_value=1000,
    value=250,
    step=50
)
run_btn = st.sidebar.button("🚀 Trafiği Analiz Et", type="primary", use_container_width=True)

if "results_df" not in st.session_state:
    st.session_state.results_df = None
    st.session_state.raw_df = None
    st.session_state.source_label = None

if run_btn:
    with st.spinner("Ağ bağlantıları taranıyor..."):
        df_raw, source_label = load_sample_dataframe(uploaded_file, selected_local_file, sample_size)
        if df_raw is None:
            st.error("Analiz edilecek veri bulunamadı. Lütfen sol menüden bir CSV dosyası yükleyin.")
        else:
            X_raw = df_raw[explainer.features].values
            X_scaled = explainer.scaler.transform(X_raw)
            X_pred = explainer.model.predict(X_scaled, batch_size=256, verbose=0)
            mse_scores = np.mean(np.square(X_scaled - X_pred), axis=1)

            res_df = pd.DataFrame({
                "Bağlantı_No": np.arange(len(mse_scores)),
                "Anomali_Skoru": mse_scores,
                "Güvenlik_Durumu": np.where(mse_scores >= explainer.threshold, "🚨 SALDIRI / RİSKLİ", "✅ GÜVENLİ")
            })
            if "label" in df_raw.columns:
                res_df["Veri_Seti_Etiketi"] = df_raw["label"].values
            elif "Label" in df_raw.columns:
                res_df["Veri_Seti_Etiketi"] = df_raw["Label"].values

            st.session_state.results_df = res_df
            st.session_state.raw_df = df_raw
            st.session_state.source_label = source_label

# --- ANALİZ SONUÇLARI ---
if st.session_state.results_df is not None:
    res_df = st.session_state.results_df
    df_raw = st.session_state.raw_df

    st.markdown(
        f'<div class="source-badge">📂 <b>Aktif Test Kaynağı:</b> {st.session_state.source_label} '
        f'&nbsp;|&nbsp; <b>Taranan Kayıt:</b> {len(res_df)} ağ bağlantısı</div>',
        unsafe_allow_html=True
    )

    total_flows = len(res_df)
    anomaly_df = res_df[res_df["Güvenlik_Durumu"] == "🚨 SALDIRI / RİSKLİ"]
    anomaly_count = len(anomaly_df)
    safe_count = total_flows - anomaly_count
    anomaly_rate = (anomaly_count / total_flows) * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("Güvenli Bağlantı", f"{safe_count} adet")
    c2.metric("Tespit Edilen Tehdit", f"{anomaly_count} adet", delta=f"%{anomaly_rate:.1f} Risk Oranı", delta_color="inverse")
    c3.metric("Güvenlik Eşik Sınırı", f"{explainer.threshold:.5f}", help="Bu değerin üzerindeki sapmalar saldırı kabul edilir.")

    # 1. Bileşen: Anlaşılır Tehdit Dağılım Grafiği (Yeşil Tema Uyumlu)
    st.subheader("📈 Ağ Trafiği Güvenlik Haritası")
    st.caption("Yeşil noktalar normal cihaz iletişimini, kırmızı noktalar güvenlik sınırını aşan şüpheli saldırıları gösterir.")

    fig, ax = plt.subplots(figsize=(12, 3.6))
    fig.patch.set_facecolor("#07130E")
    ax.set_facecolor("#0D2118")

    normal_pts = res_df[res_df["Güvenlik_Durumu"] == "✅ GÜVENLİ"]
    anom_pts = res_df[res_df["Güvenlik_Durumu"] == "🚨 SALDIRI / RİSKLİ"]

    ax.scatter(normal_pts["Bağlantı_No"], normal_pts["Anomali_Skoru"], c="#10B981", s=22, alpha=0.85, label="Güvenli Trafik")
    ax.scatter(anom_pts["Bağlantı_No"], anom_pts["Anomali_Skoru"], c="#F43F5E", s=24, alpha=0.9, label="Saldırı / Anomali")
    ax.axhline(explainer.threshold, color="#FBBF24", linestyle="--", linewidth=1.6, label=f"Güvenlik Sınırı ({explainer.threshold:.5f})")

    ax.set_yscale("log")
    ax.set_xlabel("Ağ Bağlantısı Sırası", color="#ECFDF5")
    ax.set_ylabel("Sapma Şiddeti (Log)", color="#ECFDF5")
    ax.tick_params(colors="#A7F3D0")
    for spine in ax.spines.values():
        spine.set_color("#14532D")
    ax.legend(facecolor="#07130E", edgecolor="#10B981", labelcolor="#ECFDF5")
    ax.grid(alpha=0.18, color="#34D399")
    st.pyplot(fig)

    st.divider()

    # 2. ve 3. Bileşen: Kök Neden Açıklaması
    # 2. ve 3. Bileşen: Kök Neden Açıklaması
    st.subheader("🔍 Seçili Bağlantı İncelemesi (Açıklanabilir Analiz)")

    col_left, col_right = st.columns([1, 1.35])

    with col_left:
        st.markdown("**Riskli Bulunan Bağlantılar (İlk 50 Kayıt)**")
        if anomaly_count == 0:
            st.success("İncelenen trafikte riskli bağlantı bulunmadı.")
        else:
            st.dataframe(anomaly_df.head(50), use_container_width=True, height=310)

        # Kullanıcı ister sadece risklileri, ister tüm bağlantıları seçebilsin
        filter_mode = st.radio(
            "İnceleme Listesi:",
            ["Sadece Riskli Bağlantılar", "Tüm Bağlantılar (Güvenli + Riskli)"],
            horizontal=True
        )

        selectable_df = anomaly_df if (filter_mode == "Sadece Riskli Bağlantılar" and anomaly_count > 0) else res_df

        def format_option(flow_id):
            row = res_df.loc[res_df["Bağlantı_No"] == flow_id].iloc[0]
            status_icon = "🚨 RİSKLİ" if row["Güvenlik_Durumu"] == "🚨 SALDIRI / RİSKLİ" else "✅ GÜVENLİ"
            return f"Bağlantı #{flow_id}  —  {status_icon} (Skor: {row['Anomali_Skoru']:.5f})"

        selected_id = st.selectbox(
            "İncelemek istediğiniz bağlantıyı seçin:",
            options=selectable_df["Bağlantı_No"].tolist(),
            format_func=format_option
        )

    with col_right:
        sample_row = df_raw.iloc[selected_id]
        fast_res = explainer.analyze_fast(sample_row, top_k=5)
        score = fast_res["mse_score"]
        thresh = fast_res["threshold"]
        ratio = score / thresh if thresh > 0 else 0

        # --- SEÇİLİ BAĞLANTI ÖZET KARTI ---
        label_info = ""
        if "Veri_Seti_Etiketi" in res_df.columns:
            real_label = res_df.loc[res_df["Bağlantı_No"] == selected_id, "Veri_Seti_Etiketi"].values[0]
            label_info = f" | **Veri Seti Etiketi:** `{real_label}`"

        if fast_res["is_anomaly"]:
            st.error(
                f"### 🚨 Bağlantı #{selected_id} — RİSKLİ (SALDIRI)\n"
                f"**Sapma Skoru:** `{score:.6f}` (Güvenlik sınırının **{ratio:.1f} katı**){label_info}"
            )
            st.warning(f"**🛡️ Önerilen Güvenlik Aksiyonu:** {fast_res['recommended_action']}")
        else:
            st.success(
                f"### ✅ Bağlantı #{selected_id} — GÜVENLİ (NORMAL)\n"
                f"**Sapma Skoru:** `{score:.6f}` (Güvenlik sınırı olan `{thresh:.5f}` değerinin altında){label_info}"
            )

        # En önemli 3 sebebi sade cümlelerle özetle
        top_3 = fast_res["top_contributors"][:3]
        reasons_md = "\n".join([
            f"- **{humanize_feature(item['feature'])}**: Toplam sapmanın **%{item['contribution_pct']}** kadarını oluşturuyor."
            for item in top_3
        ])
        st.info(f"**Bağlantı #{selected_id} — Öne Çıkan Ağ Davranışları:**\n{reasons_md}")

        contrib_df = pd.DataFrame([
            {
                "Özellik": humanize_feature(item["feature"]),
                "Etki (%)": item["contribution_pct"]
            }
            for item in fast_res["top_contributors"]
        ])
        st.bar_chart(contrib_df.set_index("Özellik")["Etki (%)"], color="#10B981")

        # İsteğe Bağlı Derin SHAP Analizi
        if st.button(f"🧠 Bağlantı #{selected_id} İçin Detaylı SHAP Kanıtı Üret", use_container_width=True):
            with st.spinner("Matematiksel SHAP kanıtları hesaplanıyor..."):
                shap_res = explainer.explain_shap(sample_row, top_k=5, nsamples=100)
                shap_df = pd.DataFrame([
                    {
                        "Ağ Özelliği": humanize_feature(item["feature"]),
                        "SHAP Katkı Puanı": item["shap_value"]
                    }
                    for item in shap_res
                ])
                st.markdown(f"**Bağlantı #{selected_id} — Derin SHAP Katkı Tablosu:**")
                st.dataframe(shap_df, use_container_width=True)
                st.bar_chart(shap_df.set_index("Ağ Özelliği")["SHAP Katkı Puanı"], color="#34D399")
else:
    st.info("Analizi başlatmak için sol menüden test edilecek dosyayı kontrol edip **'🚀 Trafiği Analiz Et'** butonuna tıklayın.")