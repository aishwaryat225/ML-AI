"""
predict.py

What this file does:
- Loads the trained model from outputs/model.keras
- Loads a single image from disk
- Applies the same preprocessing steps as training:
  - convert to grayscale if needed
  - resize to image_size
  - convert to RGB
  - scale to [0,1]
- Prints the predicted class name and its probability

How to use:
  python src/predict.py --image_path path/to/image.png

Tip:
- Fashion-MNIST images are simple grayscale icons.
  If you use a random internet photo, predictions may be poor until you train on real product photos.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from data import load_fashion_mnist


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--image_size", type=int, default=96)
    return parser.parse_args()


def preprocess_pil_image(img: Image.Image, image_size: int) -> np.ndarray:
    """
    Convert a PIL image into a model-ready NumPy array shaped (1, H, W, 3).

    We match training preprocessing:
    - resize
    - RGB
    - float32 in [0,1]
    """
    img = img.convert("L")                 # force grayscale so it resembles Fashion-MNIST style
    img = img.resize((image_size, image_size))
    img = img.convert("RGB")              # model expects 3 channels

    arr = np.array(img).astype("float32")
    arr = arr / 255.0                     # [0,255] -> [0,1]

    arr = np.expand_dims(arr, axis=0)     # (H,W,3) -> (1,H,W,3)
    return arr


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]
    outputs_dir = project_root / "outputs"
    model_path = outputs_dir / "model.keras"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train first:\n"
            f"  python src/train.py --fine_tune"
        )

    # Load class names from TFDS metadata (same mapping as training).
    bundle = load_fashion_mnist(image_size=args.image_size, batch_size=32, seed=42)
    class_names = bundle.class_names

    model = tf.keras.models.load_model(model_path)

    img_path = Path(args.image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    img = Image.open(img_path)
    x = preprocess_pil_image(img, args.image_size)

    probs = model.predict(x, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_name = class_names[pred_idx]
    pred_prob = float(probs[pred_idx])

    print(f"Predicted: {pred_name}  (prob={pred_prob:.4f})")


if __name__ == "__main__":
    main()