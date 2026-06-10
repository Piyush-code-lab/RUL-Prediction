import numpy as np
import pandas as pd


def compute_health_index(df: pd.DataFrame,
                         sensor_cols: list,
                         sensor_rul_corr: dict,
                         ref_min: float = None,
                         ref_max: float = None):
    df_hi = df.copy()
    df_aligned = df_hi[sensor_cols].copy()

    # Invert sensors that decrease with degradation
    for sensor in sensor_cols:
        if sensor_rul_corr[sensor] > 0:
            df_aligned[sensor] = 1 - df_aligned[sensor]

    raw_hi = df_aligned.mean(axis=1)

    # Normalize using reference min/max from train
    if ref_min is None:
        ref_min = raw_hi.min()
    if ref_max is None:
        ref_max = raw_hi.max()

    health_index = 1 - ((raw_hi - ref_min) /
                        (ref_max - ref_min))
    health_index = health_index.clip(0, 1)

    df_hi['health_index_feature'] = health_index
    df_hi['health_index'] = health_index

    return df_hi, ref_min, ref_max


def create_sequences(df: pd.DataFrame,
                     sensor_cols: list,
                     sequence_length: int):
    X, y = [], []

    for engine_id in df['engine_id'].unique():
        engine_data = df[
            df['engine_id'] == engine_id
        ].sort_values('cycle')

        sensor_data = engine_data[sensor_cols].values
        rul_data = engine_data['RUL'].values

        for i in range(len(sensor_data) - sequence_length + 1):
            X.append(sensor_data[i:i + sequence_length])
            y.append(rul_data[i + sequence_length - 1])

    return np.array(X), np.array(y)


def create_test_sequences(df: pd.DataFrame,
                          sensor_cols: list,
                          sequence_length: int):
    X_test = []

    for engine_id in df['engine_id'].unique():
        engine_data = df[
            df['engine_id'] == engine_id
        ].sort_values('cycle')

        sensor_data = engine_data[sensor_cols].values

        if len(sensor_data) >= sequence_length:
            X_test.append(sensor_data[-sequence_length:])
        else:
            # FIX: Edge Padding instead of Zero Padding
            pad_size = sequence_length - len(sensor_data)
            padding = np.tile(sensor_data[0], (pad_size, 1))
            padded = np.vstack([padding, sensor_data])
            X_test.append(padded)

    return np.array(X_test)


def run_feature_engineering(train: pd.DataFrame,
                             test: pd.DataFrame,
                             sensor_cols: list,
                             sensor_cols_with_hi: list,
                             sensor_rul_corr: dict,
                             sequence_length: int):
    # Compute health index for train
    train_hi, ref_min, ref_max = compute_health_index(
        train, sensor_cols, sensor_rul_corr
    )

    # Compute health index for test using train reference
    test_hi, _, _ = compute_health_index(
        test, sensor_cols, sensor_rul_corr,
        ref_min=ref_min, ref_max=ref_max
    )

    # Create sequences
    X_train, y_train = create_sequences(
        train_hi, sensor_cols_with_hi, sequence_length
    )
    X_test = create_test_sequences(
        test_hi, sensor_cols_with_hi, sequence_length
    )

    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"X_test: {X_test.shape}")

    return X_train, y_train, X_test, train_hi, test_hi