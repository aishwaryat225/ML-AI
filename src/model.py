"""
model.py

What this file does:
- Builds the neural network architecture using transfer learning.
- Uses MobileNetV2 (pretrained on ImageNet) as a feature extractor.
- Adds a small classifier head for 10 Fashion-MNIST classes.

Key idea (transfer learning):
- The base model has learned general visual features.
- We reuse those features, then train a smaller final layer for our categories.

Why we resize and convert to RGB:
- ImageNet backbones expect 3-channel images and larger input sizes.
"""

from __future__ import annotations

from typing import Optional

import tensorflow as tf


def build_model(
    num_classes: int,
    image_size: int = 96,
    base_trainable: bool = False,
) -> tf.keras.Model:
    """
    Create a MobileNetV2-based classifier.

    Inputs:
    - image_size: the height/width of the input after resizing in data.py
    - base_trainable: whether the pretrained backbone is trainable

    Design choices:
    - We add a Rescaling layer to map [0,1] -> [-1,1].
      MobileNetV2 was trained with this style of scaling.
    - We use GlobalAveragePooling2D instead of Flatten:
      it reduces parameters and tends to generalize better.
    """
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image")

    # Our data pipeline outputs images in [0, 1].
    # MobileNetV2 expects values in [-1, 1].
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0, name="to_minus1_plus1")(inputs)

    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,      # remove ImageNet classifier head
        weights="imagenet",
        input_shape=(image_size, image_size, 3),
    )

    # BatchNorm layers behave differently in training vs inference.
    # Freezing the base at first makes training simpler and more stable on small datasets.
    base_model.trainable = base_trainable

    x = base_model(x, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.2, name="dropout")(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="class_probs",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="fashion_mnist_mobilenetv2")
    return model


def compile_model(model: tf.keras.Model, learning_rate: float = 1e-3) -> None:
    """
    Compile with a standard setup for multi-class classification.

    Loss:
    - SparseCategoricalCrossentropy: labels are integers 0..9 (not one-hot).

    Metric:
    - accuracy: proportion of correct predictions.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )