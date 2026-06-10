import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error


def compute_metrics(y_true: np.ndarray,
                    y_pred: np.ndarray) -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = np.mean(np.abs(y_pred - y_true))
    nasa = nasa_score(y_true, y_pred)

    print(f"RMSE: {rmse:.2f} cycles")
    print(f"MAE:  {mae:.2f} cycles")
    print(f"NASA Score: {nasa:.2f}")

    return {"rmse": rmse, "mae": mae, "nasa": nasa}


def nasa_score(y_true: np.ndarray,
               y_pred: np.ndarray) -> float:
    diff = y_pred - y_true
    score = np.where(
        diff < 0,
        np.exp(-diff / 13) - 1,
        np.exp(diff / 10) - 1
    )
    return float(np.sum(score))


def plot_predictions(y_true: np.ndarray,
                     y_pred: np.ndarray,
                     rmse: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(y_true, label='Actual RUL',
            color='steelblue', linewidth=2)
    ax.plot(y_pred, label='Predicted RUL',
            color='orange', linewidth=2, linestyle='--')
    ax.fill_between(
        range(len(y_true)),
        y_pred - rmse,
        y_pred + rmse,
        alpha=0.2, color='orange',
        label=f'±RMSE ({rmse:.1f} cycles)'
    )
    ax.set_xlabel('Engine ID')
    ax.set_ylabel('RUL (cycles)')
    ax.set_title(f'BiLSTM + Attention — '
                 f'Predicted vs Actual RUL\n'
                 f'RMSE: {rmse:.2f}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_error_analysis(errors: np.ndarray) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Error distribution
    axes[0].hist(errors, bins=30, color='steelblue', edgecolor='white')
    axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero error')
    axes[0].axvline(x=errors.mean(), color='orange', linestyle='--', linewidth=2, label=f'Mean: {errors.mean():.1f}')
    axes[0].set_xlabel('Prediction Error (cycles)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Error Distribution\nPositive=Late, Negative=Early')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Scatter
    # FIX: Removed the "errors +" typo
    y_test = np.load('precomputed/y_test.npy')
    y_pred = np.load('precomputed/y_pred_final.npy')

    axes[1].scatter(y_test, y_pred, alpha=0.6, color='steelblue', s=50)
    axes[1].plot([0, 150], [0, 150], 'r--', linewidth=2, label='Perfect prediction')
    axes[1].fill_between([0, 150], [0, 150], [30, 180], alpha=0.1, color='red', label='Late zone (dangerous)')
    axes[1].fill_between([0, 150], [-30, 120], [0, 150], alpha=0.1, color='green', label='Early zone (conservative)')
    axes[1].set_xlabel('Actual RUL')
    axes[1].set_ylabel('Predicted RUL')
    axes[1].set_title('Actual vs Predicted')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Model Error Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

def plot_attention(attention_weights: np.ndarray,
                   engine_idx: int = 0) -> plt.Figure:
    weights = attention_weights[engine_idx]
    avg_weights = attention_weights.mean(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # Single engine
    axes[0].bar(range(len(weights)), weights,
                color='steelblue', alpha=0.7)
    axes[0].bar(range(40, 50), weights[40:],
                color='red', alpha=0.7,
                label='Most recent cycles')
    axes[0].set_title(f'Attention Weights — '
                      f'Engine {engine_idx + 1}')
    axes[0].set_xlabel('Timestep (0=oldest, 49=most recent)')
    axes[0].set_ylabel('Attention Weight')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Average across all engines
    axes[1].bar(range(len(avg_weights)), avg_weights,
                color='steelblue', alpha=0.7)
    axes[1].axvline(x=40, color='red', linestyle='--',
                    label='Last 10 cycles start')
    axes[1].set_title('Average Attention — All 100 Engines')
    axes[1].set_xlabel('Timestep (0=oldest, 49=most recent)')
    axes[1].set_ylabel('Average Attention Weight')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Attention Weight Analysis',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_health_index(engine_data,
                      engine_id: int) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(2, 1,
                                    figsize=(12, 8),
                                    sharex=True)

    ax1.plot(engine_data['cycle'],
             engine_data['health_index'],
             color='steelblue', linewidth=2)
    ax1.axhline(y=0.5, color='orange',
                linestyle='--', alpha=0.7,
                label='Warning (HI=0.5)')
    ax1.axhline(y=0.3, color='red',
                linestyle='--', alpha=0.7,
                label='Critical (HI=0.3)')
    ax1.fill_between(engine_data['cycle'],
                     engine_data['health_index'],
                     alpha=0.3, color='steelblue')
    ax1.set_ylabel('Health Index')
    ax1.set_title(f'Engine {engine_id} — '
                  f'Complete Degradation Story')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.1)

    ax2.plot(engine_data['cycle'],
             engine_data['RUL'],
             color='green', linewidth=2)
    ax2.axhline(y=30, color='red',
                linestyle='--', alpha=0.7,
                label='Critical RUL=30')
    ax2.fill_between(engine_data['cycle'],
                     engine_data['RUL'],
                     alpha=0.3, color='green')
    ax2.set_xlabel('Cycle')
    ax2.set_ylabel('Remaining Useful Life (cycles)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig