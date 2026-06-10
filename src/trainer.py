import numpy as np
import tensorflow as tf
import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Bidirectional, LSTM,
    Dense, Dropout, Flatten,
    Permute, RepeatVector,
    Multiply, Activation
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam
import joblib
import json


@keras.saving.register_keras_serializable()
class ReduceSumLayer(keras.layers.Layer):
    def call(self, x):
        return tf.reduce_sum(x, axis=1)

    def get_config(self):
        return super().get_config()


def build_attention_model(seq_len: int,
                          n_features: int) -> tf.keras.Model:
    inputs = Input(shape=(seq_len, n_features))

    lstm_out = Bidirectional(
        LSTM(64, return_sequences=True)
    )(inputs)
    lstm_out = Dropout(0.2)(lstm_out)

    attention_scores = Dense(
        1, activation='tanh'
    )(lstm_out)
    attention_scores = Flatten()(attention_scores)
    attention_weights = Activation('softmax', name='attention_weights')(attention_scores)

    attention_weights_expanded = RepeatVector(128)(
        attention_weights
    )
    attention_weights_expanded = Permute([2, 1])(
        attention_weights_expanded
    )

    context = Multiply()(
        [lstm_out, attention_weights_expanded]
    )
    context = ReduceSumLayer()(context)   # ← replaced Lambda

    x = Dense(64, activation='relu')(context)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    output = Dense(1, activation='linear')(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=output,
        name='BiLSTM_Attention'
    )
    return model


def build_explainable_model(seq_len: int,
                             n_features: int) -> tf.keras.Model:
    inputs = Input(shape=(seq_len, n_features))

    lstm_out = Bidirectional(
        LSTM(64, return_sequences=True)
    )(inputs)
    lstm_out = Dropout(0.2)(lstm_out)

    attention_scores = Dense(
        1, activation='tanh'
    )(lstm_out)
    attention_scores = Flatten()(attention_scores)
    attention_weights = Activation('softmax')(
        attention_scores
    )

    attention_weights_expanded = RepeatVector(128)(
        attention_weights
    )
    attention_weights_expanded = Permute([2, 1])(
        attention_weights_expanded
    )

    context = Multiply()(
        [lstm_out, attention_weights_expanded]
    )
    context = ReduceSumLayer()(context)   # ← replaced Lambda

    x = Dense(64, activation='relu')(context)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    output = Dense(1, activation='linear')(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=[output, attention_weights],
        name='BiLSTM_Attention_Explainable'
    )
    return model


def train_model(model: tf.keras.Model,
                X_train: np.ndarray,
                y_train: np.ndarray,
                config: dict):
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]

    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=64,
        validation_split=config["evaluation"]["test_size"],
        callbacks=callbacks,
        verbose=1
    )

    return model, history


def save_model(model: tf.keras.Model,
               path: str):
    model.save(path)
    print(f"Model saved to {path}")


def load_model(path: str) -> tf.keras.Model:
    model = tf.keras.models.load_model(
        path,
        custom_objects={"ReduceSumLayer": ReduceSumLayer}
    )
    print(f"Model loaded from {path}")
    return model


def load_scaler(path: str):
    scaler = joblib.load(path)
    print(f"Scaler loaded from {path}")
    return scaler


def load_json(path: str):
    with open(path) as f:
        data = json.load(f)
    return data