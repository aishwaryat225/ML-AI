"""
data.py

What this file does:
- Downloads Fashion-MNIST using TensorFlow Datasets (TFDS).
- Builds fast input pipelines using tf.data:
  - split train/val/test
  - resize images to match the transfer-learning backbone
  - convert grayscale -> RGB (3 channels), because ImageNet backbones expect 3 channels
  - scale pixel values to [0, 1]
  - batch + prefetch for speed

Why it matters:
- In real ML projects, most bugs and time go into data handling.
- tf.data pipelines are the standard way to feed data to TensorFlow models efficiently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, List

import tensorflow as tf
import tensorflow_datasets as tfds


@dataclass(frozen=True)
class DatasetBundle:
    """
    A small container that keeps datasets + metadata together.

    Keeping these pieces together prevents mistakes like:
    - training with one preprocessing but predicting with another
    - forgetting which label index maps to which class name
    """
    train_ds: tf.data.Dataset
    val_ds: tf.data.Dataset
    test_ds: tf.data.Dataset
    class_names: List[str]


def _preprocess_image_and_label(
    image: tf.Tensor,
    label: tf.Tensor,
    image_size: int,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Preprocess one (image, label) pair.

    Fashion-MNIST images come as:
    - dtype uint8
    - shape (28, 28, 1)  (grayscale)

    We convert to:
    - float32
    - shape (image_size, image_size, 3)  (RGB)
    - values in [0, 1]

    Why these choices:
    - MobileNetV2 expects 3 channels.
    - Transfer-learning backbones expect larger input sizes than 28x28.
    - Normalized floats make training stable.
    """
    image = tf.cast(image, tf.float32)                      # uint8 -> float32
    image = image / 255.0                                   # [0,255] -> [0,1]
    image = tf.image.resize(image, [image_size, image_size]) # 28x28 -> image_size x image_size
    image = tf.image.grayscale_to_rgb(image)                # (H,W,1) -> (H,W,3)
    return image, label


def load_fashion_mnist(
    image_size: int = 96,
    batch_size: int = 32,
    seed: int = 42,
) -> DatasetBundle:
    """
    Download and prepare Fashion-MNIST datasets.

    Splits:
    - train: 90% of TFDS "train"
    - val:   10% of TFDS "train"
    - test:  TFDS "test"

    Notes:
    - We shuffle only the training dataset.
    - We cache because Fashion-MNIST is small (fits in memory on most laptops).
    - Prefetch overlaps data preparation with model execution (less waiting).
    """
    # TFDS supports creating multiple splits in one call.
    splits = {
        "train": "train[:90%]",
        "val": "train[90%:]",
        "test": "test",
    }

    ds_dict, info = tfds.load(
        "fashion_mnist",
        split=splits,
        as_supervised=True,   # returns (image, label) instead of a dict
        with_info=True,
    )

    # The official label names are stored in TFDS metadata.
    class_names = info.features["label"].names

    autotune = tf.data.AUTOTUNE

    # Build each dataset pipeline.
    def make_pipeline(ds: tf.data.Dataset, training: bool) -> tf.data.Dataset:
        if training:
            # Shuffle before batching so each batch is mixed.
            ds = ds.shuffle(buffer_size=10_000, seed=seed, reshuffle_each_iteration=True)

        ds = ds.map(
            lambda img, lab: _preprocess_image_and_label(img, lab, image_size),
            num_parallel_calls=autotune,
        )

        # Cache to avoid repeating preprocessing work every epoch.
        ds = ds.cache()

        ds = ds.batch(batch_size)

        # Prefetch prepares the next batch while the model trains on the current batch.
        ds = ds.prefetch(autotune)

        return ds

    train_ds = make_pipeline(ds_dict["train"], training=True)
    val_ds = make_pipeline(ds_dict["val"], training=False)
    test_ds = make_pipeline(ds_dict["test"], training=False)

    return DatasetBundle(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        class_names=class_names,
    )