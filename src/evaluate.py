"""
evaluate.py

What this file does:
- Loads the trained model from outputs/model.keras
- Runs predictions on the test dataset
- Builds a confusion matrix:
  - rows: true class
  - cols: predicted class
- Saves the confusion matrix plot to outputs/confusion_matrix.png

Why a confusion matrix:
- Accuracy alone hides where the model struggles.
- A confusion matrix shows which classes get mixed up (e.g., coat vs pullover).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from data import load_fashion_mnist


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    outputs_dir = project_root / "outputs"
    model_path = outputs_dir / "model.keras"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train first:\n"
            f"  python src/train.py --fine_tune"
        )

    # Use the same preprocessing as training.
    bundle = load_fashion_mnist(image_size=96, batch_size=256, seed=42)

    model = tf.keras.models.load_model(model_path)

    y_true = []
    y_pred = []

    for batch_images, batch_labels in bundle.test_ds:
        probs = model.predict(batch_images, verbose=0)
        preds = np.argmax(probs, axis=1)
        y_pred.extend(preds.tolist())
        y_true.extend(batch_labels.numpy().tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(bundle.class_names)))

    fig = plt.figure(figsize=(8, 8))
    plt.imshow(cm)
    plt.title("Confusion Matrix (Fashion-MNIST)")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks(ticks=np.arange(len(bundle.class_names)), labels=bundle.class_names, rotation=90)
    plt.yticks(ticks=np.arange(len(bundle.class_names)), labels=bundle.class_names)

    # Add counts in each cell so the plot is readable without guessing.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()

    out_path = outputs_dir / "confusion_matrix.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print(f"Saved confusion matrix to: {out_path}")


if __name__ == "__main__":
    main()