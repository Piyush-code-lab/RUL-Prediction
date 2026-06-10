import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr
import tensorflow as tf
import joblib
import json
import yaml

from src.preprocessor import run_preprocessing
from src.trainer import ReduceSumLayer
from src.feature_engineer import (
    compute_health_index,
    create_test_sequences
)
from src.evaluator import (
    plot_predictions,
    plot_error_analysis,
    plot_attention,
    nasa_score
)

# -----------------------------------------
# LOAD ALL ARTIFACTS AT STARTUPs
# -----------------------------------------
with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)

model = tf.keras.models.load_model(
    config["model"]["path"], 
    custom_objects={"ReduceSumLayer": ReduceSumLayer}
)
scaler = joblib.load(config["model"]["scaler_path"])

with open(config["model"]["sensor_cols_path"]) as f:
    sensor_cols = json.load(f)

with open(config["model"]["sensor_cols_with_hi_path"]) as f:
    sensor_cols_with_hi = json.load(f)

with open(config["model"]["sensor_rul_corr_path"]) as f:
    sensor_rul_corr = json.load(f)

# Load precomputed results
y_test = np.load(config["precomputed"]["y_test"])
y_pred = np.load(config["precomputed"]["y_pred"])
attention_weights = np.load(config["precomputed"]["attention"])
errors = np.load(config["precomputed"]["errors"])

SEQUENCE_LENGTH = config["preprocessing"]["sequence_length"]
RMSE = config["evaluation"]["rmse"]
MAE = config["evaluation"]["mae"]
NASA = config["evaluation"]["nasa_score"]

# Precompute health index reference from train
cols = ['engine_id', 'cycle', 'op1', 'op2', 'op3'] + \
       [f's{i}' for i in range(1, 22)]
drop_cols = (config["preprocessing"]["drop_sensors"] +
             config["preprocessing"]["drop_ops"])

train_raw = pd.read_csv(
    config["data"]["train_path"],
    sep=r'\s+', header=None, names=cols
)
train_raw = train_raw.drop(columns=drop_cols)
train_raw[sensor_cols] = scaler.transform(
    train_raw[sensor_cols]
)

# Compute reference min/max for health index
df_aligned = train_raw[sensor_cols].copy()
for sensor in sensor_cols:
    if sensor_rul_corr[sensor] > 0:
        df_aligned[sensor] = 1 - df_aligned[sensor]
raw_hi = df_aligned.mean(axis=1)
HI_MIN = float(raw_hi.min())
HI_MAX = float(raw_hi.max())


# -----------------------------------------
# PREDICTION FUNCTION
# -----------------------------------------
def predict_rul(engine_id: int):
    """Predict RUL for a test engine by ID (1-100)"""
    engine_idx = engine_id - 1

    # Get sequence for this engine
    test_raw = pd.read_csv(
        config["data"]["test_path"],
        sep=r'\s+', header=None, names=cols
    )
    test_raw = test_raw.drop(columns=drop_cols)
    test_raw[sensor_cols] = scaler.transform(
        test_raw[sensor_cols]
    )

    # Compute health index
    test_hi, _, _ = compute_health_index(
        test_raw, sensor_cols, sensor_rul_corr,
        ref_min=HI_MIN, ref_max=HI_MAX
    )

    # Get sequence
    X = create_test_sequences(
        test_hi, sensor_cols_with_hi, SEQUENCE_LENGTH
    )
    sequence = X[engine_idx:engine_idx + 1]

    # Predict
    rul_pred = float(model.predict(sequence, verbose=0)[0][0])
    rul_pred = max(0, rul_pred)
    actual_rul = int(y_test[engine_idx])
    error = rul_pred - actual_rul

    # Risk level
    if rul_pred <= 30:
        risk = "🔴 CRITICAL — Schedule maintenance immediately"
        color = "red"
    elif rul_pred <= 70:
        risk = "🟡 WARNING — Plan maintenance soon"
        color = "orange"
    else:
        risk = "🟢 SAFE — Engine operating normally"
        color = "green"

    result = (
        f"## Prediction Results\n\n"
        f"**Predicted RUL:** {rul_pred:.1f} cycles\n\n"
        f"**Actual RUL:** {actual_rul} cycles\n\n"
        f"**Prediction Error:** {error:+.1f} cycles\n\n"
        f"**Confidence Band:** "
        f"{max(0, rul_pred - RMSE):.1f} — "
        f"{rul_pred + RMSE:.1f} cycles\n\n"
        f"**Status:** {risk}"
    )

    # Health index plot for this engine
    hi_values = test_hi[
        test_hi['engine_id'] == engine_id
    ]['health_index_feature'].values

    fig_hi, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hi_values, color='steelblue', linewidth=2)
    ax.axhline(y=0.5, color='orange', linestyle='--',
               alpha=0.7, label='Warning (HI=0.5)')
    ax.axhline(y=0.3, color='red', linestyle='--',
               alpha=0.7, label='Critical (HI=0.3)')
    ax.fill_between(range(len(hi_values)),
                    hi_values, alpha=0.3,
                    color='steelblue')
    ax.set_xlabel('Cycle')
    ax.set_ylabel('Health Index')
    ax.set_title(f'Engine {engine_id} — '
                 f'Health Index Degradation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.1)
    plt.tight_layout()

    # Attention plot for this engine
    weights = attention_weights[engine_idx]
    fig_att, ax2 = plt.subplots(figsize=(10, 4))
    ax2.bar(range(SEQUENCE_LENGTH), weights,
            color='steelblue', alpha=0.7)
    ax2.bar(range(40, 50), weights[40:],
            color='red', alpha=0.7,
            label='Most recent cycles')
    ax2.set_xlabel('Timestep (0=oldest, 49=most recent)')
    ax2.set_ylabel('Attention Weight')
    ax2.set_title(f'Engine {engine_id} — '
                  f'Attention Weights')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()

    return result, fig_hi, fig_att


# -----------------------------------------
# MODEL PERFORMANCE PLOTS (precomputed)
# -----------------------------------------
def get_performance_plots():
    fig1 = plot_predictions(y_test, y_pred, RMSE)

    fig2, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(errors, bins=30,
                 color='steelblue', edgecolor='white')
    axes[0].axvline(x=0, color='red', linestyle='--',
                    linewidth=2, label='Zero error')
    axes[0].axvline(x=errors.mean(), color='orange',
                    linestyle='--', linewidth=2,
                    label=f'Mean: {errors.mean():.1f}')
    axes[0].set_xlabel('Prediction Error (cycles)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Error Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_test, y_pred,
                    alpha=0.6, color='steelblue', s=50)
    axes[1].plot([0, 150], [0, 150], 'r--',
                 linewidth=2, label='Perfect prediction')
    axes[1].fill_between([0, 150], [0, 150], [30, 180],
                         alpha=0.1, color='red',
                         label='Late zone')
    axes[1].fill_between([0, 150], [-30, 120], [0, 150],
                         alpha=0.1, color='green',
                         label='Early zone')
    axes[1].set_xlabel('Actual RUL')
    axes[1].set_ylabel('Predicted RUL')
    axes[1].set_title('Actual vs Predicted')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    plt.suptitle('Model Error Analysis',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    metrics_text = (
        f"## Model Performance Metrics\n\n"
        f"| Model | RMSE | MAE | NASA Score |\n"
        f"|-------|------|-----|------------|\n"
        f"| LSTM Baseline | 17.82 | 12.66 | 640.46 |\n"
        f"| LSTM + Health Index | 15.17 | 10.93 | 441.88 |\n"
        f"| **BiLSTM + Attention + HI** | "
        f"**{RMSE}** | **{MAE}** | **{NASA}** |\n\n"
        f"**Total RMSE Improvement:** -19.2%\n\n"
        f"**Total NASA Score Improvement:** -51.3%\n\n"
        f"**Error Analysis:**\n"
        f"- Late predictions: "
        f"{int(np.sum(errors > 0))}/100\n"
        f"- Early predictions: "
        f"{int(np.sum(errors < 0))}/100\n"
        f"- Large errors (>30 cycles): "
        f"{int(np.sum(np.abs(errors) > 30))}/100\n"
        f"- Mean error: {errors.mean():.2f} cycles\n"
    )

    return fig1, fig2, metrics_text


# -----------------------------------------
# GRADIO INTERFACE
# -----------------------------------------
with gr.Blocks(title="Aircraft Engine RUL Prediction",
               theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        "# ✈️ Aircraft Engine RUL Prediction\n"
        "### Predictive Maintenance using "
        "BiLSTM + Attention + Health Index\n"
        "NASA CMAPSS FD001 Dataset | "
        f"RMSE: {RMSE} cycles | "
        f"NASA Score: {NASA}"
    )

    with gr.Tabs():

        # TAB 1 — PREDICTION
        with gr.Tab("🔮 Predict RUL"):
            gr.Markdown(
                "Select a test engine (1-100) to predict "
                "its Remaining Useful Life."
            )
            with gr.Row():
                engine_input = gr.Slider(
                    minimum=1, maximum=100,
                    value=1, step=1,
                    label="Engine ID (1-100)"
                )
                predict_btn = gr.Button(
                    "Predict", variant="primary"
                )

            result_text = gr.Markdown()

            with gr.Row():
                hi_plot = gr.Plot(
                    label="Health Index Degradation"
                )
                att_plot = gr.Plot(
                    label="Attention Weights"
                )

            predict_btn.click(
                fn=predict_rul,
                inputs=[engine_input],
                outputs=[result_text, hi_plot, att_plot]
            )

        # TAB 2 — MODEL PERFORMANCE
        with gr.Tab("📊 Model Performance"):
            perf_btn = gr.Button(
                "Load Performance Analysis",
                variant="primary"
            )
            metrics_text = gr.Markdown()

            with gr.Row():
                pred_plot = gr.Plot(
                    label="Predicted vs Actual RUL"
                )
                error_plot = gr.Plot(
                    label="Error Analysis"
                )

            perf_btn.click(
                fn=get_performance_plots,
                inputs=[],
                outputs=[pred_plot, error_plot,
                         metrics_text]
            )

        # TAB 3 — ABOUT
        with gr.Tab("ℹ️ About"):
            gr.Markdown(
                "## About This Project\n\n"
                "### Problem\n"
                "Predict the Remaining Useful Life (RUL) "
                "of aircraft engines from sensor data to "
                "enable predictive maintenance.\n\n"
                "### Dataset\n"
                "NASA CMAPSS FD001 — 100 engines with "
                "21 sensors recorded every cycle until "
                "failure.\n\n"
                "### Architecture\n"
                "- **Bidirectional LSTM** — reads sensor "
                "sequences forward and backward\n"
                "- **Attention Mechanism** — learns which "
                "cycles matter most for prediction\n"
                "- **Health Index** — single interpretable "
                "degradation score from 14 sensors\n\n"
                "### Key Results\n"
                f"- RMSE: **{RMSE} cycles**\n"
                f"- NASA Score: **{NASA}** "
                "(51.3% improvement over baseline)\n"
                "- Model focuses 3x more attention on "
                "recent cycles\n\n"
                "### Interpretability\n"
                "- **Health Index:** Shows collective "
                "sensor degradation from 1.0 to 0.0\n"
                "- **Attention Weights:** Shows which "
                "timesteps the model focuses on\n\n"
                "### Built By\n"
                "Piyush | IIT Kharagpur | "
                "Mechanical Engineering"
            )

if __name__ == "__main__":
    demo.launch()