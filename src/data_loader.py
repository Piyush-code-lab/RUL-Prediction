import pandas as pd
import numpy as np
import yaml
import json
import joblib
import tensorflow as tf
import keras


@keras.saving.register_keras_serializable()
class ReduceSumLayer(keras.layers.Layer):
    def call(self, x):
        return tf.reduce_sum(x, axis=1)

    def get_config(self):
        return super().get_config()


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def load_raw_data(config: dict):
    cols = ['engine_id', 'cycle', 'op1', 'op2', 'op3'] + \
           [f's{i}' for i in range(1, 22)]

    train = pd.read_csv(
        config["data"]["train_path"],
        sep=r'\s+', header=None, names=cols
    )
    test = pd.read_csv(
        config["data"]["test_path"],
        sep=r'\s+', header=None, names=cols
    )
    rul = pd.read_csv(
        config["data"]["rul_path"],
        header=None, names=['RUL']
    )

    print(f"Train loaded: {train.shape}")
    print(f"Test loaded: {test.shape}")
    print(f"RUL loaded: {rul.shape}")

    return train, test, rul


def load_model_artifacts(config: dict):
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

    print("Model and artifacts loaded.")
    return model, scaler, sensor_cols, \
           sensor_cols_with_hi, sensor_rul_corr


def load_precomputed(config: dict):
    y_test = np.load(config["precomputed"]["y_test"])
    y_pred = np.load(config["precomputed"]["y_pred"])
    attention = np.load(config["precomputed"]["attention"])
    errors = np.load(config["precomputed"]["errors"])

    print("Precomputed results loaded.")
    return y_test, y_pred, attention, errors