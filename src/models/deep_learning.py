"""Modeles deep learning (LSTM/CNN1D) et callbacks d'entrainement."""
import time

import tensorflow as tf

from src.config import RANDOM_SEED, SEQUENCE_LENGTH
from src.models.factory import register_model


class MaxTimeCallback(tf.keras.callbacks.Callback):
    """Stop training when elapsed wall time exceeds max_minutes."""

    def __init__(self, max_minutes: int = 15):
        super().__init__()
        self.max_seconds = max_minutes * 60
        self._start = None

    def on_train_begin(self, logs=None):
        self._start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        if self._start is None:
            return
        if time.time() - self._start > self.max_seconds:
            self.model.stop_training = True


@register_model("lstm")
def build_lstm(n_features=14, seq_len=SEQUENCE_LENGTH, **kw):
    """LSTM(64) -> Dropout -> LSTM(32) -> Dropout -> Dense(16,relu) -> Dense(1)."""
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(seq_len, n_features)),
            tf.keras.layers.LSTM(64, return_sequences=True),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.LSTM(32),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=[tf.keras.metrics.RootMeanSquaredError()])
    return model


@register_model("cnn1d")
def build_cnn1d(n_features=14, seq_len=SEQUENCE_LENGTH, **kw):
    """Conv1D(64,3) -> BN -> Pool -> Conv1D(32,3) -> BN -> GAP -> Dense(32,relu) -> Dense(1)."""
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(seq_len, n_features)),
            tf.keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling1D(pool_size=2),
            tf.keras.layers.Conv1D(32, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=[tf.keras.metrics.RootMeanSquaredError()])
    return model


def get_dl_callbacks(patience=5, max_minutes=15):
    """Retourne des callbacks standards pour stabiliser l'entrainement DL."""
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(1, patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
        MaxTimeCallback(max_minutes=max_minutes),
    ]
