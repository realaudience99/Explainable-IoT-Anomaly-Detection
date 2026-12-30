# 🛡️ XAI-IDS: Explainable IoT Anomaly Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.1-FF6F00?logo=tensorflow)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-SOC%20Dashboard-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**XAI-IDS** is an ultra-lightweight (**45.4 KB**), unsupervised, and explainable Intrusion Detection System designed for resource-constrained IoT and Edge environments. Trained exclusively on benign network traffic from the **CIC-IoT2023** dataset, it detects zero-day attacks without relying on attack signatures and eliminates the "black-box" problem through a **Two-Layer Hybrid Explainable AI (XAI)** engine.

---

## ✨ Key Highlights

* **Zero-Day Detection (Unsupervised):** Uses a symmetric bottleneck Autoencoder (`26 → 18 → 9 → 18 → 26`) trained solely on **1,098,126 benign flows** to flag unseen anomalies via Mean Squared Error (MSE) reconstruction loss.
* **Edge-Ready Footprint:** At just **45.4 KB** with **0.00095 ms** per-flow inference latency on standard CPU, the model is ready for real-time deployment on IoT gateways and Edge nodes.
* **Minimal Alert Fatigue:** Employs **Youden's J (`TPR - FPR`)** statistical threshold optimization, slashing the False Positive Rate (FPR) from **27.20% down to 0.11%** (a 99.6% reduction).
* **Two-Layer Hybrid XAI:**
  1. **Layer 1 (Instant Root-Cause):** Computes feature-level MSE contribution in milliseconds and translates technical network metrics into clear, actionable SOC recommendations (e.g., rate-limiting, quarantine, traffic filtering).
  2. **Layer 2 (Deep Proof):** Runs on-demand **Kernel SHAP** on critical alerts to provide mathematical attribution without slowing down real-time traffic inspection.
* **Privacy-by-Design:** Processes only network flow metadata (packet sizes, rates, TCP flags, protocols) — never inspecting or storing packet payloads or PII.

---

## 📊 Performance Benchmarks

Evaluated on **1,460,869 unseen mixed test flows** (`Merged01.csv` & `Merged02.csv`) from the [CIC-IoT2023 Dataset](https://www.unb.ca/cic/datasets/iotdataset-2023.html) on a standard CPU:

| Metric | F1-Optimized Threshold | Youden's J Threshold (Final) | Engineering Impact |
| :--- | :---: | :---: | :--- |
| **F1-Score** | 99.22% | **98.75%** | High detection balance preserved |
| **ROC-AUC** | 99.36% | **99.36%** | Strong class separability |
| **Precision** | 99.35% | **100.00%** | Near-zero false alerts |
| **Recall** | 99.10% | **97.54%** | Captures 97.5%+ of attacks |
| **False Positive Rate (FPR)** | 27.20% | **0.11%** | **99.6% fewer false alarms** (36 FP / 34,217 benign) |
| **Inference Latency** | 0.00096 ms | **0.00095 ms** | Sub-microsecond real-time speed |
| **Model Size** | 45.4 KB | **45.4 KB** | Ultra-lightweight Edge compatibility |

---

## 🏗️ System Architecture

```text
Network Flow Metadata (26 Selected Features)
        │
        ▼
Two-Stage Scaling (StandardScaler → MinMaxScaler)
        │
        ▼
Unsupervised Autoencoder (26 → 18 → 9 → 18 → 26)
        │
        ▼
MSE Reconstruction Error vs. Youden's J Threshold (0.0087268)
        ├── Normal Flow ──► Marked Safe
        └── Anomaly     ──► Hybrid XAI Engine
                              ├── Layer 1: Instant MSE Attribution + SOC Action Plan
                              └── Layer 2: On-Demand Kernel SHAP Proof
