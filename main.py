import argparse
import matplotlib.pyplot as plt
import tensorflow as tf
from src.data_loader import (
    load_config,
    load_raw_data,
    load_model_artifacts,
    load_precomputed
)
from src.preprocessor import run_preprocessing
from src.feature_engineer import run_feature_engineering
from src.trainer import (
    build_attention_model,
    train_model,
    save_model
)
from src.evaluator import (
    compute_metrics,
    plot_predictions,
    plot_error_analysis,
    plot_attention,
    plot_health_index
)


def main():
    # -----------------------------------------
    # ARGUMENT PARSER
    # -----------------------------------------
    parser = argparse.ArgumentParser(
        description='RUL Prediction Pipeline'
    )
    parser.add_argument(
        '--retrain',
        action='store_true',
        help='Retrain model from scratch. '
             'WARNING: overwrites saved model.'
    )
    args = parser.parse_args()

    # -----------------------------------------
    # LOAD CONFIG
    # -----------------------------------------
    config = load_config("configs/config.yaml")
    print("✅ Config loaded.")

    # -----------------------------------------
    # LOAD RAW DATA
    # -----------------------------------------
    train, test, rul = load_raw_data(config)
    print("✅ Data loaded.")

    # -----------------------------------------
    # LOAD MODEL ARTIFACTS
    # -----------------------------------------
    model, scaler, sensor_cols, \
    sensor_cols_with_hi, sensor_rul_corr = \
        load_model_artifacts(config)
    print("✅ Model artifacts loaded.")

    # -----------------------------------------
    # PREPROCESSING
    # -----------------------------------------
    train, test, scaler = run_preprocessing(
        train, test, config,
        sensor_cols, scaler
    )
    print("✅ Preprocessing complete.")

    # -----------------------------------------
    # FEATURE ENGINEERING
    # -----------------------------------------
    X_train, y_train, X_test, \
    train_hi, test_hi = run_feature_engineering(
        train, test,
        sensor_cols,
        sensor_cols_with_hi,
        sensor_rul_corr,
        config["preprocessing"]["sequence_length"]
    )
    print("✅ Feature engineering complete.")

    # -----------------------------------------
    # RETRAIN OR LOAD PRECOMPUTED
    # -----------------------------------------
    if args.retrain:
        print("\nRetraining mode activated.")
        print("Training from scratch...")

        model = build_attention_model(
            config["preprocessing"]["sequence_length"],
            len(sensor_cols_with_hi)
        )
        model, history = train_model(
            model, X_train, y_train, config
        )
        save_model(model, config["model"]["path"])
        print("✅ Model retrained and saved.")

        # Generate new predictions
        import numpy as np
        y_pred = model.predict(X_test).flatten()
        y_test = rul['RUL'].values
        errors = y_pred - y_test
        # 1. Create a sub-model that isolates the attention layer
        attention_layer_model = tf.keras.Model(
            inputs=model.input, 
            outputs=model.get_layer('attention_weights').output
        )
        
        # 2. Run the test data through it to create the 'attention_weights' variable
        attention_weights = attention_layer_model.predict(X_test)
        # Save new precomputed results
        np.save(config["precomputed"]["y_pred"], y_pred)
        np.save(config["precomputed"]["y_test"], y_test)
        np.save(config["precomputed"]["errors"], errors)
        np.save(config["precomputed"]["attention"], attention_weights) # <--- ADDED
        print("✅ New predictions and attention weights saved.")
        

    else:
        print("\n  Using existing saved model.")
        print("Loading precomputed results...")

        y_test, y_pred, \
        attention_weights, errors = \
            load_precomputed(config)
        print("Precomputed results loaded.")

    # -----------------------------------------
    # EVALUATE
    # -----------------------------------------
    print("\n=== Model Performance ===")
    metrics = compute_metrics(y_test, y_pred)

    # -----------------------------------------
    # PLOTS
    # -----------------------------------------
    print("\nGenerating plots...")

    fig1 = plot_predictions(
        y_test, y_pred, metrics["rmse"]
    )
    plt.show()

    fig2 = plot_error_analysis(errors)
    plt.show()

    
    fig3 = plot_attention(attention_weights, engine_idx=0 )
    plt.show()

    fig4 = plot_health_index(
        train_hi[train_hi['engine_id'] == 3], 3
    )
    plt.show()

    print("\n✅ Pipeline complete.")
    print("\nUsage:")
    print("  Normal run:  python main.py")
    print("  Retrain:     python main.py --retrain")


if __name__ == "__main__":
    main()