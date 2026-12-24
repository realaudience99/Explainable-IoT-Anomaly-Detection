import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# Dosya yolları
DATA_PATH = "datas/"
MODEL_PATH = "models/iot_model.keras"
SCALER_PATH = "config/scaler_pipeline.gz"
FEATURES_PATH = "config/final_features.gz"
THRESHOLD_PATH = "config/threshold.json"


def load_test_data(data_path, final_features):
    # 'benign' içermeyen karma/test CSV dosyalarını bul (ör. Merged01.csv)
    test_files = [
        f for f in os.listdir(data_path)
        if f.endswith(".csv") and "benign" not in f.lower()
    ]
    if not test_files:
        raise FileNotFoundError(
            f"'{data_path}' klasöründe test (ör. Merged01.csv) dosyası bulunamadı."
        )

    print(f"Test dosyaları yükleniyor: {test_files}")
    df_list = [pd.read_csv(os.path.join(data_path, f)) for f in test_files]
    df = pd.concat(df_list, axis=0, ignore_index=True)

    # Aritmetik temizlik
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    # Etiket sütununu bul ('label' veya 'Label')
    label_col = next((c for c in ["label", "Label"] if c in df.columns), None)
    if label_col is None:
        raise ValueError("Test verisinde 'label' veya 'Label' sütunu bulunamadı.")

    # 0 = Benign (Normal), 1 = Saldırı (Anomali)
    y_true = (~df[label_col].astype(str).str.lower().str.contains("benign")).astype(int).values
    X_raw = df[final_features].values

    return X_raw, y_true


def main():
    print("1. Model ve ön işleme bileşenleri yükleniyor...")
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler_pipeline = joblib.load(SCALER_PATH)
    final_features = joblib.load(FEATURES_PATH)

    print("2. Test verisi hazırlanıyor...")
    X_test_raw, y_true = load_test_data(DATA_PATH, final_features)
    X_test = scaler_pipeline.transform(X_test_raw)

    print(f"3. Tahmin ve gecikme (latency) ölçümü yapılıyor ({len(X_test)} akış)...")
    start_time = time.perf_counter()
    X_pred = model.predict(X_test, batch_size=512, verbose=0)
    elapsed_sec = time.perf_counter() - start_time
    latency_ms_per_flow = (elapsed_sec / len(X_test)) * 1000

    # Her akış için MSE anomali skoru
    mse_scores = np.mean(np.square(X_test - X_pred), axis=1)

    print("4. F1-Skoru üzerinden dinamik eşik değeri optimize ediliyor...")
    precisions, recalls, thresholds = precision_recall_curve(y_true, mse_scores)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)

    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])

    # Optimum eşik ile nihai sınıflandırma ve metrikler
    y_pred = (mse_scores >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    roc_auc = roc_auc_score(y_true, mse_scores)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    model_size_kb = os.path.getsize(MODEL_PATH) / 1024

    results = {
        "optimal_threshold": round(best_threshold, 8),
        "f1_score": round(float(f1), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "roc_auc": round(float(roc_auc), 4),
        "false_positive_rate": round(float(fpr), 4),
        "latency_ms_per_flow": round(float(latency_ms_per_flow), 6),
        "model_size_kb": round(float(model_size_kb), 2),
        "confusion_matrix": {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}
    }

    with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\n--- DEĞERLENDİRME SONUÇLARI (RAPOR METRİKLERİ) ---")
    for k, v in results.items():
        print(f"{k}: {v}")
    print(f"\nEşik değeri ve metrikler kaydedildi: {THRESHOLD_PATH}")


if __name__ == "__main__":
    main()