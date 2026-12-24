import json
import joblib
import numpy as np
import pandas as pd
import shap
import tensorflow as tf

MODEL_PATH = "models/iot_model.keras"
SCALER_PATH = "config/scaler_pipeline.gz"
FEATURES_PATH = "config/final_features.gz"
THRESHOLD_PATH = "config/threshold.json"
SHAP_BG_PATH = "config/shap_background.npy"


class IoTAnomalyExplainer:
    def __init__(self):
        self.model = tf.keras.models.load_model(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        self.features = joblib.load(FEATURES_PATH)

        with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
            self.threshold = json.load(f)["optimal_threshold"]

        self.shap_background = np.load(SHAP_BG_PATH)
        self._shap_explainer = None  # Sadece talep edildiğinde başlatılır

    def _mse_predict_fn(self, X_scaled):
        """SHAP için her satırın MSE anomali skorunu döndüren yardımcı fonksiyon."""
        reconstructed = self.model.predict(X_scaled, verbose=0)
        return np.mean(np.square(X_scaled - reconstructed), axis=1)

    def _prepare_sample(self, sample):
        """Tek bir akışı (dict, Series veya 1D array) ölçeklenmiş 2D matrise çevirir."""
        if isinstance(sample, dict):
            arr = np.array([[sample[f] for f in self.features]], dtype=np.float32)
        elif isinstance(sample, pd.Series):
            arr = sample[self.features].values.reshape(1, -1).astype(np.float32)
        else:
            arr = np.asarray(sample, dtype=np.float32).reshape(1, -1)
        return self.scaler.transform(arr)

    def _recommend_action(self, top_features):
        """Sapma yapan özelliklere göre operatöre aksiyon önerisi üretir."""
        names = {f["feature"].lower() for f in top_features}
        if any("syn" in n or "rst" in n or "fin" in n for n in names):
            return "Olası TCP/SYN Flood veya Port Tarama: Kaynak IP'yi hız sınırına (rate-limit) al veya izole et."
        if any("udp" in n or "rate" in n for n in names):
            return "Olası Hacimsel DDoS / UDP Flood: Ağ geçidinde trafik filtreleme kuralı uygula."
        if any("http" in n or "dns" in n or "ssh" in n for n in names):
            return "Olası Uygulama Katmanı / Brute-Force Saldırısı: İlgili port oturumlarını incele ve kimlik doğrulamayı kısıtla."
        return "Olağan dışı IoT cihaz davranışı: Cihazı karantinaya al ve paket dökümünü (PCAP) incele."

    def analyze_fast(self, sample, top_k=3):
        """1. Katman: Anlık anomali tespiti ve özellik bazlı MSE kök neden analizi."""
        X_scaled = self._prepare_sample(sample)
        X_pred = self.model.predict(X_scaled, verbose=0)

        feature_errors = np.square(X_scaled[0] - X_pred[0])
        mse_score = float(np.mean(feature_errors))
        is_anomaly = mse_score >= self.threshold

        total_err = float(np.sum(feature_errors)) + 1e-10
        top_idx = np.argsort(feature_errors)[::-1][:top_k]

        top_contributors = [
            {
                "feature": self.features[i],
                "squared_error": round(float(feature_errors[i]), 6),
                "contribution_pct": round(float((feature_errors[i] / total_err) * 100), 2)
            }
            for i in top_idx
        ]

        return {
            "is_anomaly": bool(is_anomaly),
            "mse_score": round(mse_score, 8),
            "threshold": self.threshold,
            "top_contributors": top_contributors,
            "recommended_action": (
                self._recommend_action(top_contributors)
                if is_anomaly
                else "Normal trafik: Aksiyon gerekmiyor."
            )
        }

    def explain_shap(self, sample, top_k=5, nsamples=100):
        """2. Katman: Kritik alarmlar için isteğe bağlı Kernel SHAP açıklaması."""
        if self._shap_explainer is None:
            self._shap_explainer = shap.KernelExplainer(
                self._mse_predict_fn, self.shap_background
            )

        X_scaled = self._prepare_sample(sample)
        shap_values = self._shap_explainer.shap_values(X_scaled, nsamples=nsamples)
        vals = np.asarray(shap_values).flatten()

        top_idx = np.argsort(np.abs(vals))[::-1][:top_k]
        return [
            {
                "feature": self.features[i],
                "shap_value": round(float(vals[i]), 6)
            }
            for i in top_idx
        ]


if __name__ == "__main__":
    print("IoTAnomalyExplainer modülü hazır. Eğitim ve değerlendirme sonrası import edilerek kullanılabilir.")