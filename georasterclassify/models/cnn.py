"""Small per-pixel Keras CNN (light U-Net encoder/decoder).

This is a **per-pixel segmentation** model, not a tile classifier: two downsampling
stages encode context, two upsampling stages with skip connections restore the input
grid, and a 1x1 convolution emits a five-class softmax at every pixel. That makes the
CNN directly comparable to the Random Forest pixel baseline and lets whole-scene
prediction produce a dense raster.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from georasterclassify.classes import N_CLASSES
from georasterclassify.config import PipelineConfig


def _conv_block(x: tf.Tensor, filters: int) -> tf.Tensor:
    """Two 3x3 convolutions with batch norm and ReLU."""

    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    return x


def build_cnn(input_shape: tuple[int, int, int], n_classes: int = N_CLASSES) -> keras.Model:
    """Build the light U-Net with per-pixel softmax outputs.

    ``input_shape`` is ``(height, width, channels)`` and should be
    ``(tile_size, tile_size, n_features)``.
    """

    inputs = keras.Input(shape=input_shape, name="features")
    skip_64 = _conv_block(inputs, 16)
    x = layers.MaxPooling2D(2)(skip_64)
    skip_32 = _conv_block(x, 32)
    x = layers.MaxPooling2D(2)(skip_32)
    x = _conv_block(x, 64)

    x = layers.UpSampling2D(2)(x)
    x = layers.Concatenate()([x, skip_32])
    x = _conv_block(x, 32)
    x = layers.UpSampling2D(2)(x)
    x = layers.Concatenate()([x, skip_64])
    x = _conv_block(x, 16)
    outputs = layers.Conv2D(n_classes, 1, activation="softmax", name="class_prob")(x)
    return keras.Model(inputs, outputs, name="grc_unet")


def _masked_sparse_ce(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Sparse categorical cross-entropy that ignores label 0 (nodata)."""

    y_true = tf.cast(y_true, tf.int32)
    mask = y_true > 0
    # Labels are 1..n_classes with 0 meaning nodata; Keras expects 0..n_classes-1.
    safe_labels = tf.where(mask, y_true - 1, tf.zeros_like(y_true))
    loss = keras.losses.sparse_categorical_crossentropy(safe_labels, y_pred)
    loss = loss * tf.cast(mask, y_pred.dtype)
    return tf.reduce_sum(loss) / (tf.reduce_sum(tf.cast(mask, y_pred.dtype)) + 1e-7)


class MaskedSparseCategoricalAccuracy(keras.metrics.Metric):
    """Pixel accuracy over valid (label > 0) pixels only."""

    def __init__(self, name: str = "masked_accuracy", **kwargs) -> None:
        super().__init__(name=name, **kwargs)
        self.correct = self.add_weight(name="correct", initializer="zeros")
        self.total = self.add_weight(name="total", initializer="zeros")

    def update_state(self, y_true: tf.Tensor, y_pred: tf.Tensor, sample_weight=None) -> None:
        """Accumulate correct and total valid pixels."""

        y_true = tf.cast(y_true, tf.int32)
        predictions = tf.argmax(y_pred, axis=-1, output_type=tf.int32) + 1
        mask = y_true > 0
        self.correct.assign_add(
            tf.reduce_sum(tf.cast(tf.logical_and(tf.equal(predictions, y_true), mask), tf.float32))
        )
        self.total.assign_add(tf.reduce_sum(tf.cast(mask, tf.float32)))

    def result(self) -> tf.Tensor:
        """Return accuracy or zero when no valid pixels were seen."""

        return self.correct / (self.total + 1e-7)

    def reset_state(self) -> None:
        """Reset counters between epochs."""

        self.correct.assign(0.0)
        self.total.assign(0.0)


@dataclass
class CNNTrainResult:
    """Trained CNN, Keras history, and log metadata."""

    model: keras.Model
    history: keras.callbacks.History
    val_accuracy: float
    train_seconds: float
    epochs_run: int
    best_val_loss: float


def load_cnn_model(path: str) -> keras.Model:
    """Load a saved ``.keras`` model with the custom masked loss/metric registered."""

    return keras.models.load_model(
        path,
        custom_objects={
            "_masked_sparse_ce": _masked_sparse_ce,
            "MaskedSparseCategoricalAccuracy": MaskedSparseCategoricalAccuracy,
        },
    )


def predict_tiles(
    model: keras.Model, features: np.ndarray, batch_size: int = 8
) -> np.ndarray:
    """Predict class ids (1..n_classes) for ``[N, C, H, W]`` feature tiles."""

    channels_last = np.asarray(features, dtype=np.float32).transpose(0, 2, 3, 1)
    probabilities = model.predict(channels_last, batch_size=batch_size, verbose=0)
    return (np.argmax(probabilities, axis=-1) + 1).astype(np.uint8)


def _to_channels_last(dataset: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Transpose ``[N,C,H,W]`` features to Keras ``[N,H,W,C]``."""

    features = np.asarray(dataset["features"], dtype=np.float32)
    labels = np.asarray(dataset["labels"], dtype=np.int32)
    return features.transpose(0, 2, 3, 1), labels


def train_cnn(
    train: Mapping[str, np.ndarray],
    val: Mapping[str, np.ndarray],
    config: PipelineConfig,
) -> CNNTrainResult:
    """Train the per-pixel U-Net with early stopping on validation loss."""

    keras.utils.set_random_seed(config.random_seed)
    train_x, train_y = _to_channels_last(train)
    val_x, val_y = _to_channels_last(val)
    model = build_cnn((train_x.shape[1], train_x.shape[2], train_x.shape[3]), N_CLASSES)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=_masked_sparse_ce,
        metrics=[MaskedSparseCategoricalAccuracy()],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.cnn_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
        ),
    ]
    started = time.perf_counter()
    history = model.fit(
        train_x,
        train_y,
        validation_data=(val_x, val_y),
        batch_size=config.cnn_batch_size,
        epochs=config.cnn_epochs,
        callbacks=callbacks,
        verbose=2,
    )
    train_seconds = time.perf_counter() - started

    predictions = model.predict(val_x, batch_size=config.cnn_batch_size, verbose=0)
    predicted = np.argmax(predictions, axis=-1) + 1
    valid = val_y > 0
    val_accuracy = float(np.mean(predicted[valid] == val_y[valid]))
    best_val_loss = float(min(history.history["val_loss"]))
    return CNNTrainResult(
        model=model,
        history=history,
        val_accuracy=val_accuracy,
        train_seconds=train_seconds,
        epochs_run=len(history.history["loss"]),
        best_val_loss=best_val_loss,
    )
