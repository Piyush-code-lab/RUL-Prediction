---
title: RUL Prediction
emoji: ✈️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
python_version: "3.10"
---
# ✈️ Aircraft Engine RUL Prediction
### Predictive Maintenance using BiLSTM + Attention + Health Index

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-orange)
![RMSE](https://img.shields.io/badge/RMSE-14.39_cycles-green)
![NASA Score](https://img.shields.io/badge/NASA_Score-311.98-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A production-grade deep learning pipeline for predicting the **Remaining Useful Life (RUL)** of aircraft engines from multivariate sensor time-series data. Built on NASA's CMAPSS dataset, this project combines Bidirectional LSTM with a custom attention mechanism and an engineered Health Index for interpretable, accurate predictive maintenance.

**Live Demo:** [Hugging Face Spaces](#) *(link after deployment)*

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Why This Matters](#why-this-matters)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Key Innovations](#key-innovations)
- [Results](#results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Key Design Decisions](#key-design-decisions)
- [Interview Discussion Points](#interview-discussion-points)
- [Future Improvements](#future-improvements)

---

## Problem Statement

Aircraft engines degrade over time due to mechanical wear and thermal fatigue. Predicting **exactly when an engine will fail** allows maintenance teams to:

- Schedule repairs **before** catastrophic failure
- Avoid **unnecessary early replacements** (costly and wasteful)
- Optimize fleet availability and reduce downtime

Given a sequence of 14 sensor readings over the last 50 operational cycles, our model predicts how many cycles the engine has remaining before failure.

---

## Why This Matters

Predictive maintenance is a multi-billion dollar industry. Unplanned downtime in aviation costs operators approximately **$150,000 per hour** per grounded aircraft. A model that accurately predicts failure 50+ cycles in advance enables:

- **Condition-based maintenance** replacing fixed-interval schedules
- **Risk-stratified fleet management** — prioritize the most degraded engines
- **Regulatory compliance** — explainable AI for safety-critical decisions

---

## Dataset

**NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation)**

| File | Engines | Rows | Description |
|------|---------|------|-------------|
| train_FD001.txt | 100 | 20,631 | Full run-to-failure sequences |
| test_FD001.txt | 100 | 13,096 | Truncated sequences (predict RUL) |
| RUL_FD001.txt | 100 | 100 | Ground truth RUL values |

**Key statistics:**
- 21 sensors per cycle (14 used after variance filtering)
- Engine lifetimes: min 128 cycles, max 362 cycles, mean 206 cycles
- Single operating condition (FD001 — simplest subset)
- No missing values

**Sensor filtering:** 7 sensors with near-zero variance dropped
(`s1, s5, s6, s10, s16, s18, s19`) — constant throughout engine life, carry no degradation signal.

---

## Architecture

```
Input: (batch, 50 timesteps, 15 features)
         [14 sensors + Health Index]
              |
    ┌─────────┴─────────┐
    │  Bidirectional     │
    │  LSTM (64 units    │
    │  each direction)   │
    └─────────┬─────────┘
              │ (batch, 50, 128)
         Dropout(0.2)
              │
    ┌─────────┴─────────┐
    │  Attention         │
    │  Mechanism         │
    │  (learns which     │
    │  timesteps matter) │
    └─────────┬─────────┘
              │ Softmax weights (batch, 50)
              │
    Weighted Sum → Context (batch, 128)
              │
         Dense(64, ReLU)
         Dropout(0.2)
         Dense(32, ReLU)
         Dense(1, Linear)
              │
    Output: Predicted RUL (cycles)
```

**Total parameters:** 51,458 — lightweight and efficient

---

## Key Innovations

### 1. Health Index
Instead of relying on 14 raw sensor values, we engineer a single interpretable **Health Index** (HI) that captures collective engine degradation:

```
HI = 1 — normalized(mean of aligned sensors)
   = 1.0 when engine is healthy
   = 0.0 when engine reaches failure
```

Sensors are direction-aligned using RUL correlation before averaging:
- Sensors that **increase** with degradation (negative RUL correlation): used directly
- Sensors that **decrease** with degradation (positive RUL correlation): inverted (1 - value)

This gives a single, physically meaningful degradation score that mirrors how real maintenance engineers think.

### 2. Bidirectional LSTM
Reads each 50-cycle sensor sequence both **forward** (cycle 1→50) and **backward** (cycle 50→1) within the fixed historical window. This allows the model to better understand degradation patterns by contextualizing each cycle relative to both earlier and later observations in the same window.

**Note:** Both directions read only historical data — no future cycles are accessed. This is valid because we always provide a complete 50-cycle window before inference.

### 3. Custom Attention Mechanism
Learns which of the 50 timesteps are most important for predicting RUL:

```python
attention_weights = softmax(Dense(1, tanh)(LSTM_output))
context = weighted_sum(LSTM_output, attention_weights)
```

**Finding:** Attention weights show a U-shape pattern — the model focuses on:
- **Early cycles (0-5):** Learning the engine's baseline healthy state
- **Recent cycles (45-50):** Detecting degradation acceleration

### 4. Edge Padding for Short Sequences
Test engines with fewer than 50 cycles are padded by **repeating the first real observation** rather than padding with zeros. Zero padding injected artificial sensor drops that confused the attention mechanism.

### 5. NASA Asymmetric Scoring Function
Beyond RMSE, we implement the original NASA scoring function that penalizes **late predictions exponentially more** than early ones:

```python
score = exp(-error/13) - 1  if error < 0  (predicted early)
      = exp(error/10) - 1   if error > 0  (predicted late)
```

Late predictions are more dangerous — an engine failing unexpectedly is catastrophic. This metric captures real operational risk.

---

## Results

### Model Progression

| Model | RMSE | MAE | NASA Score | Improvement |
|-------|------|-----|------------|-------------|
| LSTM Baseline | 17.82 | 12.66 | 640.46 | — |
| LSTM + Health Index | 15.17 | 10.93 | 441.88 | RMSE -14.9% |
| **BiLSTM + Attention + HI** | **14.39** | **11.06** | **311.98** | **RMSE -19.2%** |

### Error Analysis (100 Test Engines)

- **Late predictions (dangerous):** 50/100
- **Early predictions (conservative):** 50/100
- **Large errors (>30 cycles):** 9/100
- **Mean error:** -1.96 cycles (slightly conservative — correct bias for safety)

### Attention Finding

Average attention weights across all 100 test engines show a U-shape:
- Recent cycles (40-50) receive highest attention (0.035-0.040)
- Middle cycles (15-35) receive lowest attention (~0.013)
- The model learned to focus on baseline establishment and recent degradation

---

## Project Structure

```
rul-prediction/
├── configs/
│   └── config.yaml              ← all hyperparameters and paths
├── data/
│   ├── train_FD001.txt          ← NASA CMAPSS training data
│   ├── test_FD001.txt           ← NASA CMAPSS test data
│   └── RUL_FD001.txt            ← ground truth RUL values
├── models/
│   ├── bilstm_attention_model.keras  ← trained model
│   ├── scaler.pkl               ← fitted MinMaxScaler
│   ├── sensor_cols.json         ← 14 sensor column names
│   ├── sensor_cols_with_hi.json ← 15 feature names (+ HI)
│   └── sensor_rul_corr.json     ← sensor-RUL correlations
├── precomputed/
│   ├── y_test.npy               ← ground truth RUL (100,)
│   ├── y_pred_final.npy         ← model predictions (100,)
│   ├── attention_weights.npy    ← attention weights (100, 50)
│   └── errors.npy               ← prediction errors (100,)
├── src/
│   ├── __init__.py
│   ├── data_loader.py           ← load data and model artifacts
│   ├── preprocessor.py          ← cleaning, RUL engineering, normalization
│   ├── feature_engineer.py      ← health index, sliding windows
│   ├── trainer.py               ← model architecture and training
│   └── evaluator.py             ← metrics and visualizations
├── app.py                       ← Gradio deployment app
├── main.py                      ← end-to-end pipeline entry point
├── requirements.txt
└── README.md
```

---

## Installation

### Prerequisites
- Python 3.10+

### Steps

**1. Clone the repository**
```bash
git clone https://github.com/Piyush-code-lab/rul-prediction.git
cd rul-prediction
```

**2. Create and activate virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## Usage

### Run the web application
```bash
python app.py
```

Open `http://127.0.0.1:7860` in your browser.

**Tab 1 — Predict RUL:**
Select any test engine (1-100) and click Predict to get:
- Predicted RUL with confidence band
- Risk status (Safe / Warning / Critical)
- Health Index degradation curve
- Attention weight visualization

**Tab 2 — Model Performance:**
Click Load to see:
- Predicted vs Actual RUL for all 100 engines
- Error distribution analysis
- Model comparison table

**Tab 3 — About:**
Project overview, architecture, and results.

### Run the full pipeline
```bash
# Use existing saved model (default)
python main.py

# Retrain from scratch (overwrites saved model)
python main.py --retrain
```

### Configuration
All settings are in `configs/config.yaml`:
- Data file paths
- Sensors to drop
- RUL cap (125 cycles)
- Sequence length (50 cycles)
- Model hyperparameters

---

## Key Design Decisions

**Why RUL cap at 125 cycles?**
Early in engine life, sensor readings are nearly identical regardless of absolute RUL — the degradation signal only emerges in the final ~125 cycles. Training on uncapped values forces the model to distinguish identical sensor patterns with different targets, creating noise. Capping focuses learning where it matters.

**Why sequence length of 50 cycles?**
The shortest engine in the training set lived 128 cycles. A sequence of 50 cycles is short enough that every engine generates at least one training sample, while long enough to capture degradation trends.

**Why Bidirectional LSTM?**
Within a fixed 50-cycle window, reading both directions helps the model contextualize early cycles relative to later ones. Both directions use only historical data — no future cycles are accessed.

**Why edge padding over zero padding?**
Zero padding injected artificial sensor value drops that the attention mechanism interpreted as degradation signals, corrupting predictions for short-history engines.

**Why NASA Score alongside RMSE?**
RMSE treats all errors equally. In safety-critical maintenance, predicting failure too late (engine dies unexpectedly) is exponentially worse than predicting too early. The asymmetric NASA scoring function captures this operational reality.

**Why Health Index as a feature?**
Rather than letting the model discover sensor relationships from scratch, the Health Index encodes domain knowledge — all sensors collectively degrade together. Adding it as a 15th feature improved RMSE from 17.82 to 15.17 cycles.

---

## Interview Discussion Points

**On the BiLSTM concern:**
*"In true online streaming prediction, a BiLSTM would be inappropriate as future cycles don't exist. However, our deployment scenario provides a fixed 50-cycle historical window before making any prediction — both LSTM directions read within that same past window. If this were a streaming system predicting after every individual new cycle, I would switch to a unidirectional causal architecture."*

**On the attention finding:**
*"The U-shape attention pattern was not imposed — the model discovered it purely from data. High attention on early cycles makes physical sense: the model needs to learn each engine's baseline healthy state. High attention on recent cycles captures the degradation acceleration. This mirrors how a human engineer would assess an engine: compare current readings to historical baseline."*

**On model complexity:**
*"At 51,458 parameters, the BiLSTM+Attention model is actually smaller than the plain LSTM (124,737 parameters) while achieving better performance. The attention mechanism is more parameter-efficient than stacking LSTM layers."*

---

## Future Improvements

- Integrate FD002, FD003, FD004 with operating condition normalization
- Monte Carlo Dropout for uncertainty quantification (prediction intervals)
- Transformer-based architecture (temporal self-attention without recurrence)
- Physics-informed loss function embedding engine degradation equations
- Real-time streaming inference pipeline with sliding window updates

---

## Tech Stack

- **Deep Learning:** TensorFlow / Keras
- **Data:** NumPy, Pandas, scikit-learn
- **Deployment:** Gradio, Hugging Face Spaces
- **Visualization:** Matplotlib

---

## Author

**Piyush Jaiswal** — Mechanical Engineering, IIT Kharagpur

*This project combines domain knowledge from mechanical engineering (engine thermodynamics, fatigue mechanics) with modern deep learning to solve a real industrial predictive maintenance problem.*

---

## License

MIT License