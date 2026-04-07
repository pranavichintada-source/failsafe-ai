# 🚀 FailSafe AI: Predictive Failure Intelligence & Decision Engine

A real-time AI decision intelligence system that predicts failure, explains why, and recommends optimal actions.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Status](https://img.shields.io/badge/Status-Active-success)
![AI](https://img.shields.io/badge/AI-LSTM%20%7C%20Explainability-purple)
![Type](https://img.shields.io/badge/Type-Predictive%20Maintenance-orange)

---

## 🎥 UI Demo

👉 **Watch the system in action:**  
[Demo Video] https://youtu.be/IX5bQTE9X4k

---

## 🌍 Overview

FailSafe AI is an **AI-powered decision intelligence system** designed to predict system failures before they happen and recommend optimal actions in real time.

Instead of just detecting anomalies, this system answers the critical question:

> **"What should we do next?"**

It combines:
- anomaly detection  
- failure prediction (LSTM + ML)  
- explainability (feature importance)  
- decision optimization  

into a unified **mission-control-style dashboard**.

---

## 🧠 Core Capabilities

### 🔍 Predict Failure Before It Happens
- Uses **LSTM sequence modeling**
- Detects temporal patterns in system behavior

### ⚠️ Real-Time Risk Scoring
- Combines anomaly + model outputs  
- Generates a **dynamic risk score (0–100%)**

### 🧩 Explainability Engine
- Identifies:
  - risk-increasing features  
  - stabilizing signals  
- Makes AI decisions transparent

### ⚙️ Decision Engine
- Evaluates multiple actions  
- Scores based on:
  - risk reduction  
  - cost  
  - mission impact  
- Outputs **best action**

### 🧪 What-If Simulator
- Simulate operator decisions  
- Observe changes in:
  - risk score  
  - failure probability  
  - system stability  

---

## 📊 Example Output

```json
{
  "unit_number": 48,
  "risk_score": 100,
  "lstm_failure_probability": 0.999,
  "RUL": 0,
  "top_action": "Switch to backup system"
}
```

---

## 🛰️ Dashboard (Mission Control UI)

Features:
- 🌍 Earth-centered system visualization  
- 🚨 mission alert system  
- 📡 live telemetry streaming  
- 🧠 explainability panels  
- 📊 risk trends  
- ⚙️ recommended actions  
- 🧪 what-if simulation  
- 🧩 subsystem health monitoring  

---

## 🏗️ Architecture

```text
Raw Telemetry Data
        ↓
Preprocessing + Feature Engineering
        ↓
Anomaly Detection Model
        ↓
LSTM Sequence Model (Failure Prediction)
        ↓
Risk Scoring Engine
        ↓
Explainability Layer
        ↓
Decision Optimization Engine
        ↓
Dashboard (Streamlit UI)
```

---

## 🧪 Models Used

### 1. Anomaly Detection
- Detects abnormal behavior  
- Outputs anomaly score + flag  

### 2. Explainability Model
- Feature importance  
- Identifies risk drivers  

### 3. LSTM Model
- Captures time-based patterns  
- Predicts failure probability  

---

## 📈 Model Performance

| Model | Precision | Recall | F1 Score |
|------|--------|--------|---------|
| Failure Predictor | 0.88 | 0.87 | 0.88 |
| LSTM Model | 0.97 | 0.94 | 0.95 |

---

## ⚙️ Tech Stack

- Python  
- Pandas / NumPy  
- Scikit-learn  
- PyTorch (LSTM)  
- FastAPI  
- Streamlit  

---

## 🚀 How to Run

### Backend
```bash
uvicorn src.api.main:app --reload
```

### Dashboard
```bash
streamlit run dashboard.py
```

---

## 💡 What Makes This Different

Most systems:
- detect anomalies  

FailSafe AI:
- predicts failure  
- explains why  
- recommends actions  
- simulates decisions  

👉 Moves from **monitoring → intelligence → decision-making**

---

## 🔮 Future Improvements

- Real-time streaming telemetry  
- Multi-unit monitoring  
- Reinforcement learning decision systems  
- Cloud deployment  
- AI assistant integration  

---

## 📚 Data Source

NASA Turbofan Engine Degradation Simulation Dataset (CMAPSS)

---

## 👤 Author

Built by a Computer Science student focused on:
- Artificial Intelligence  
- Decision Systems  
- Real-world impact  

---

## 📖 Citation and Attribution

If you use this project in research, presentations, or derivative work, please reference this repository.

This project was developed as a proof-of-concept for uncertainty-aware decision optimization in intelligent systems.

For questions or collaboration, feel free to open an issue.

---

## ⭐ Final Thought

This project is not just about predicting failure.

It’s about building systems that:

> **understand risk, explain it, and act on it.**

---

Last updated: April 2026