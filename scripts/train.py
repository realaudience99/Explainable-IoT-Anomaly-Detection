import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# Klasör yolları
DATA_PATH = "datas/"
MODEL_PATH = "models/iot_model.keras"
SCALER_PATH = "config/scaler_pipeline.gz"
FEATURES_PATH = "config/final_features.gz"
SHAP_BG_PATH = "config/shap_background.npy"

os.makedirs("models", exist_ok=True)
os.makedirs("config", exist_ok=True)

PROTECTED_COLUMNS = [
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "ack_flag_number", "ece_flag_number", "cwr_flag_number",
    "HTTP", "HTTPS", "DNS", "SSH", "UDP"
]


def load_benign_data(data_path):
    benign_files = [
        f for f in os.listdir(data_path)
        if "benign" in f.lower() and f.endswith(".csv")
    ]
    if not benign_files:
        raise FileNotFoundError(f"'{data_path}' klasöründe 'benign' içeren CSV bulunamadı.")

    df_list = [pd.read_csv(os.path.join(data_path, f)) for f in benign_files]
    full_df = pd.concat(df_list, axis=0, ignore_index=True)

    # Aritmetik temizlik (NaN / Inf)
    full_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    full_df.dropna(inplace=True)

    # Etiket ve zaman damgası gibi sütunları çıkar
    drop_meta = [c for c in ["label", "ts", "Label"] if c in full_df.columns]
    full_df.drop(columns=drop_meta, inplace=True)

    return full_df


def select_features(df, corr_threshold=0.95, var_threshold=0.0001):
    # Sadece veri setinde gerçekten var olan korumalı sütunları al
    protected = [c for c in PROTECTED_COLUMNS if c in df.columns]

    # 1. Korelasyon analizi (korumalı sütunlar elenmez)
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [
        col for col in upper.columns
        if col not in protected and any(upper[col] > corr_threshold)
    ]
    df_reduced = df.drop(columns=to_drop)
    print(f"Korelasyon elemesi ile çıkarılan sütun sayısı: {len(to_drop)}")

    # 2. Varyans analizi (korumalı olmayan kalan sütunlar üzerinde)
    cols_to_check = [c for c in df_reduced.columns if c not in protected]
    temp_scaler = MinMaxScaler()
    X_temp = temp_scaler.fit_transform(df_reduced[cols_to_check])

    selector = VarianceThreshold(threshold=var_threshold)
    selector.fit(X_temp)
    remaining_cols = [
        col for col, keep in zip(cols_to_check, selector.get_support()) if keep
    ]

    final_features = protected + remaining_cols
    print(f"Seçilen nihai öznitelik sayısı: {len(final_features)}")
    return final_features


def build_autoencoder(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(18, activation="relu"),
        layers.Dense(9, activation="relu"),   # Darboğaz (Bottleneck)
        layers.Dense(18, activation="relu"),
        layers.Dense(input_dim, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def main():
    print("1. Benign eğitim verisi yükleniyor...")
    df_raw = load_benign_data(DATA_PATH)

    print("2. Öznitelik seçimi yapılıyor...")
    final_features = select_features(df_raw)
    X_selected = df_raw[final_features].values

    print("3. İki aşamalı ölçekleme (StandardScaler -> MinMaxScaler) uygulanıyor...")
    scaler_pipeline = Pipeline([
        ("standard", StandardScaler()),
        ("minmax", MinMaxScaler())
    ])
    X_train = scaler_pipeline.fit_transform(X_selected)

    # SHAP KernelExplainer için 100 örneklik hafif arka plan verisi sakla
    rng = np.random.default_rng(42)
    bg_indices = rng.choice(X_train.shape[0], size=min(100, X_train.shape[0]), replace=False)
    np.save(SHAP_BG_PATH, X_train[bg_indices])

    print(f"4. Autoencoder eğitimi başlıyor ({X_train.shape[0]} satır, {X_train.shape[1]} özellik)...")
    autoencoder = build_autoencoder(X_train.shape[1])

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    autoencoder.fit(
        X_train, X_train,
        epochs=30,
        batch_size=512,
        shuffle=True,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1
    )

    # Modeli ve ön işleme bileşenlerini kaydet
    autoencoder.save(MODEL_PATH)
    joblib.dump(scaler_pipeline, SCALER_PATH)
    joblib.dump(final_features, FEATURES_PATH)

    print("\nEğitim tamamlandı!")
    print(f"- Model: {MODEL_PATH}")
    print(f"- Scaler: {SCALER_PATH}")
    print(f"- Özellikler: {FEATURES_PATH}")
    print(f"- SHAP Arka Planı: {SHAP_BG_PATH}")


if __name__ == "__main__":
    main()