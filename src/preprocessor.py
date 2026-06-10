import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def drop_columns(train: pd.DataFrame,
                 test: pd.DataFrame,
                 config: dict):
    drop_cols = (config["preprocessing"]["drop_sensors"] +
                 config["preprocessing"]["drop_ops"])

    train = train.drop(columns=drop_cols)
    test = test.drop(columns=drop_cols)

    print(f"Dropped {len(drop_cols)} columns.")
    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")

    return train, test


def add_rul(train: pd.DataFrame, config: dict):
    rul_cap = config["preprocessing"]["rul_cap"]

    max_cycles = train.groupby('engine_id')['cycle']\
                      .max().reset_index()
    max_cycles.columns = ['engine_id', 'max_cycle']

    train = train.merge(max_cycles, on='engine_id', how='left')
    train['RUL'] = train['max_cycle'] - train['cycle']
    train = train.drop(columns=['max_cycle'])
    train['RUL'] = train['RUL'].clip(upper=rul_cap)

    print(f"RUL added and capped at {rul_cap}.")
    return train


def normalize(train: pd.DataFrame,
              test: pd.DataFrame,
              sensor_cols: list,
              scaler: MinMaxScaler = None):
    if scaler is None:
        scaler = MinMaxScaler()
        train[sensor_cols] = scaler.fit_transform(
            train[sensor_cols]
        )
    else:
        train[sensor_cols] = scaler.transform(
            train[sensor_cols]
        )

    test[sensor_cols] = scaler.transform(test[sensor_cols])

    print("Normalization complete.")
    return train, test, scaler


def run_preprocessing(train: pd.DataFrame,
                      test: pd.DataFrame,
                      config: dict,
                      sensor_cols: list,
                      scaler=None):
    train, test = drop_columns(train, test, config)
    train = add_rul(train, config)
    train, test, scaler = normalize(
        train, test, sensor_cols, scaler
    )

    print(f"Preprocessing complete.")
    print(f"Train: {train.shape}, Test: {test.shape}")

    return train, test, scaler