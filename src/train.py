"""
train.py

What this file does:
- Loads Fashion-MNIST via TFDS (through data.py)
- Builds a transfer-learning model (through model.py)
- Trains in two phases:
  Phase 1: freeze the backbone, train the classifier head
  Phase 2: unfreeze a small part of the backbone (fine-tuning) with a smaller learning rate
- Saves:
  - the trained model to outputs/model.keras
  - a JSON file with metrics to outputs/metrics.json

Why two phases:
- Phase 1 learns a good classifier head without changing pretrained features.
- Phase 2 adjusts some pretrained layers to match the Fashion-MNIST domain.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf

from data import load_fashion_mnist
from model import build_model, compile_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_size", type=int, default=96)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs_head", type=int, default=8)
    parser.add_argument("--epochs_finetune", type=int, default=3)
    parser.add_argument("--lr_head", type=float, default=1e-3)
    parser.add_argument("--lr_finetune", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fine_tune", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]
    outputs_dir = project_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Load datasets + label names.
    bundle = load_fashion_mnist(
        image_size=args.image_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    num_classes = len(bundle.class_names)

    # Phase 1 model: base frozen.
    model = build_model(
        num_classes=num_classes,
        image_size=args.image_size,
        base_trainable=False,
    )
    compile_model(model, learning_rate=args.lr_head)

    callbacks = [
        # Stops training if validation loss stops improving.
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        )
    ]

    history_head = model.fit(
        bundle.train_ds,
        validation_data=bundle.val_ds,
        epochs=args.epochs_head,
        callbacks=callbacks,
    )

    # Optional Phase 2: fine-tune a portion of the backbone.
    history_finetune = None
    if args.fine_tune:
        # Unfreeze the backbone.
        model.get_layer(index=2).trainable = True  # base model is the 3rd layer in our graph
        compile_model(model, learning_rate=args.lr_finetune)

        history_finetune = model.fit(
            bundle.train_ds,
            validation_data=bundle.val_ds,
            epochs=args.epochs_finetune,
            callbacks=callbacks,
        )

    # Final test evaluation.
    test_loss, test_acc = model.evaluate(bundle.test_ds, verbose=0)

    # Save model in Keras format (easy to reload).
    model_path = outputs_dir / "model.keras"
    model.save(model_path)

    # Save metrics in JSON for GitHub-friendly tracking.
    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs_head": args.epochs_head,
        "epochs_finetune": args.epochs_finetune if args.fine_tune else 0,
        "lr_head": args.lr_head,
        "lr_finetune": args.lr_finetune if args.fine_tune else None,
        "fine_tune": bool(args.fine_tune),
        "class_names": bundle.class_names,
    }

    metrics_path = outputs_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"Saved model to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()