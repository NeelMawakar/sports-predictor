"""A small Keras network per league.

TensorFlow is imported inside the functions that need it, so the rest of the package works on
machines where it can't be loaded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

SEED = 20
HIDDEN_UNITS = (32, 16)
L2 = 1e-4
DROPOUT = 0.2
LEARNING_RATE = 1e-3
BATCH_SIZE = 128
MAX_EPOCHS = 200
PATIENCE = 12


@dataclass(frozen=True)
class TrainedModel:
    network: Any  # a keras.Model that returns logits
    mean: np.ndarray
    scale: np.ndarray
    temperature: float


def fit_normalisation(inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation per column. Constant columns get a scale of 1."""
    scale = inputs.std(axis=0)
    return inputs.mean(axis=0), np.where(scale > 1e-8, scale, 1.0)


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, outcomes: np.ndarray) -> float:
    """The divisor of the logits, from 0.1 to 10, that minimises log loss."""

    def loss(log_temperature: float) -> float:
        scaled = logits / math.exp(log_temperature)
        top = scaled.max(axis=1)
        log_total = top + np.log(np.exp(scaled - top[:, None]).sum(axis=1))
        return float((log_total - scaled[np.arange(len(outcomes)), outcomes]).mean())

    # Log loss has a single minimum in the temperature, so a ternary search finds it.
    low, high = math.log(0.1), math.log(10)
    for _ in range(60):
        third = (high - low) / 3
        if loss(low + third) < loss(high - third):
            high -= third
        else:
            low += third
    return math.exp((low + high) / 2)


def train(
    train_inputs: np.ndarray,
    train_outcomes: np.ndarray,
    validation_inputs: np.ndarray,
    validation_outcomes: np.ndarray,
    classes: int,
    seed: int = SEED,
) -> TrainedModel:
    """Fit the network on training games. Early stopping and the temperature use validation games.

    Outcomes are class indexes, so games without one (ties in leagues without draws) must already
    have been dropped.
    """
    for name, outcomes in (("training", train_outcomes), ("validation", validation_outcomes)):
        if len(outcomes) == 0:
            raise ValueError(f"no {name} games")
        if outcomes.min() < 0 or outcomes.max() >= classes:
            raise ValueError(f"{name} outcomes must be between 0 and {classes - 1}")

    import tensorflow as tf

    keras = tf.keras
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()

    mean, scale = fit_normalisation(train_inputs)
    layers = [keras.Input((train_inputs.shape[1],))]
    for units in HIDDEN_UNITS:
        layers.append(
            keras.layers.Dense(
                units, activation="relu", kernel_regularizer=keras.regularizers.L2(L2)
            )
        )
        layers.append(keras.layers.Dropout(DROPOUT))
    # Logits rather than probabilities: `predict` applies the temperature before the softmax.
    layers.append(keras.layers.Dense(classes))
    network = keras.Sequential(layers)
    cross_entropy = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    network.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss=cross_entropy,
        metrics=[keras.metrics.SparseCategoricalCrossentropy(from_logits=True, name="log_loss")],
    )
    scaled_validation = (validation_inputs - mean) / scale
    network.fit(
        (train_inputs - mean) / scale,
        train_outcomes,
        validation_data=(scaled_validation, validation_outcomes),
        batch_size=BATCH_SIZE,
        epochs=MAX_EPOCHS,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_log_loss", mode="min", patience=PATIENCE, restore_best_weights=True
            )
        ],
        verbose=0,
    )
    logits = network.predict(scaled_validation, batch_size=4096, verbose=0)
    temperature = fit_temperature(logits.astype(float), validation_outcomes)
    return TrainedModel(network, mean, scale, temperature)


def predict(model: TrainedModel, inputs: np.ndarray) -> np.ndarray:
    """Calibrated probabilities, one row per game and one column per class."""
    if len(inputs) == 0:
        return np.empty((0, model.network.output_shape[-1]))
    logits = model.network.predict((inputs - model.mean) / model.scale, batch_size=4096, verbose=0)
    return softmax(logits.astype(float) / model.temperature)
