"""Train a lightweight 3-layer CNN on Google Quick, Draw! bitmap data
and export it to TensorFlow.js LayersModel format for client-side inference.

Usage:
    python training/train_model.py
    python training/train_model.py --data-dir /path/to/cache --epochs 12 --samples 10000
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from numpy.lib import format as np_format
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

CLASSES = [
    "apple",
    "bicycle",
    "car",
    "cat",
    "clock",
    "cloud",
    "crown",
    "fish",
    "flower",
    "guitar",
    "house",
    "key",
    "star",
    "sun",
    "umbrella",
]

GCS_BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap"
SHARD_SIZE_BYTES = 4 * 1024 * 1024  # 4 MB standard TF.js shard size
IMAGE_BYTES = 28 * 28


def download_class_npy(class_name: str, data_dir: Path, samples_per_class: int) -> Path:
    """Download a class .npy bitmap file from Google's Quick, Draw! GCS bucket.

    Uses HTTP Range requests to fetch the .npy header plus the needed rows (~7.8 MB
    for 10,000 samples instead of ~120 MB), falling back to a full download if needed.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    dest_path = data_dir / f"{class_name}.npy"
    if dest_path.exists() and dest_path.stat().st_size > 0:
        existing = np.load(dest_path, mmap_mode="r")
        if existing.shape[0] >= samples_per_class:
            return dest_path

    encoded_name = urllib.parse.quote(f"{class_name}.npy")
    url = f"{GCS_BASE_URL}/{encoded_name}"
    tmp_path = data_dir / f"{class_name}.npy.part"

    bytes_needed = samples_per_class * IMAGE_BYTES + 4096
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "quick-draw-trainer/1.0",
            "Range": f"bytes=0-{bytes_needed - 1}",
        },
    )

    with urllib.request.urlopen(req, timeout=120) as resp:
        status = getattr(resp, "status", 200)
        if status == 206:
            raw = resp.read()
            buf = io.BytesIO(raw)
            version = np_format.read_magic(buf)
            if version == (1, 0):
                shape, fortran_order, dtype = np_format.read_array_header_1_0(buf)
            elif version == (2, 0):
                shape, fortran_order, dtype = np_format.read_array_header_2_0(buf)
            else:
                shape, fortran_order, dtype = np_format._read_array_header(buf, version)

            if fortran_order or dtype != np.dtype(np.uint8) or len(shape) != 2 or shape[1] != IMAGE_BYTES:
                raise ValueError(f"Unexpected .npy layout for '{class_name}': shape={shape}, dtype={dtype}")
            if shape[0] < samples_per_class:
                raise ValueError(f"Class '{class_name}' only has {shape[0]} samples, need {samples_per_class}.")

            pixel_bytes = buf.read(samples_per_class * IMAGE_BYTES)
            if len(pixel_bytes) < samples_per_class * IMAGE_BYTES:
                raise IOError(f"Short range read for '{class_name}': got {len(pixel_bytes)} bytes")

            arr = np.frombuffer(pixel_bytes, dtype=np.uint8).reshape((samples_per_class, IMAGE_BYTES))
            with open(tmp_path, "wb") as out_f:
                np.save(out_f, arr)
        else:
            with open(tmp_path, "wb") as out_f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)

    tmp_path.replace(dest_path)
    return dest_path


def download_all_classes(
    classes: list[str],
    data_dir: Path,
    samples_per_class: int,
    max_workers: int = 5,
) -> dict[str, Path]:
    """Download all class .npy files in parallel."""
    print(f"Downloading {len(classes)} Quick, Draw! .npy datasets into {data_dir} ...")
    paths: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_cls = {
            executor.submit(download_class_npy, cls, data_dir, samples_per_class): cls
            for cls in classes
        }
        for future in as_completed(future_to_cls):
            cls = future_to_cls[future]
            path = future.result()
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"  [ok] {cls:10s} ({size_mb:.2f} MB)")
            paths[cls] = path
    return paths


def load_dataset(
    classes: list[str],
    paths: dict[str, Path],
    samples_per_class: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load samples_per_class images per class, normalize to [0, 1], reshape to (28, 28, 1),
    and return stratified train/validation splits (85% / 15%)."""
    rng = np.random.default_rng(seed)
    x_train_parts: list[np.ndarray] = []
    y_train_parts: list[np.ndarray] = []
    x_val_parts: list[np.ndarray] = []
    y_val_parts: list[np.ndarray] = []

    val_count = int(samples_per_class * 0.15)
    train_count = samples_per_class - val_count

    for class_idx, cls in enumerate(classes):
        arr = np.load(paths[cls], mmap_mode="r")
        if arr.shape[0] < samples_per_class:
            raise ValueError(
                f"Class '{cls}' only has {arr.shape[0]} samples, need {samples_per_class}."
            )
        subset = np.array(arr[:samples_per_class], dtype=np.float32) / 255.0
        subset = subset.reshape((-1, 28, 28, 1))

        perm = rng.permutation(samples_per_class)
        subset = subset[perm]

        x_train_parts.append(subset[:train_count])
        y_train_parts.append(np.full(train_count, class_idx, dtype=np.int32))
        x_val_parts.append(subset[train_count:])
        y_val_parts.append(np.full(val_count, class_idx, dtype=np.int32))

    x_train = np.concatenate(x_train_parts, axis=0)
    y_train = np.concatenate(y_train_parts, axis=0)
    x_val = np.concatenate(x_val_parts, axis=0)
    y_val = np.concatenate(y_val_parts, axis=0)

    train_perm = rng.permutation(len(x_train))
    val_perm = rng.permutation(len(x_val))

    return (
        x_train[train_perm],
        y_train[train_perm],
        x_val[val_perm],
        y_val[val_perm],
    )


def build_data_augmentation() -> keras.Sequential:
    """Build a training-only augmentation pipeline (kept outside the exported TF.js model)."""
    return keras.Sequential(
        [
            layers.RandomRotation(0.08, fill_mode="constant", fill_value=0.0),
            layers.RandomZoom(0.1, fill_mode="constant", fill_value=0.0),
            layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=0.0),
        ],
        name="data_augmentation",
    )


def make_datasets(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int,
    seed: int,
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """Build tf.data.Dataset pipelines with light augmentation applied only to training batches."""
    augmentation = build_data_augmentation()
    autotune = tf.data.AUTOTUNE

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(
            buffer_size=min(len(x_train), 50_000),
            seed=seed,
            reshuffle_each_iteration=True,
        )
        .batch(batch_size)
        .map(
            lambda images, labels: (augmentation(images, training=True), labels),
            num_parallel_calls=autotune,
        )
        .prefetch(autotune)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(batch_size)
        .prefetch(autotune)
    )

    return train_ds, val_ds


def build_model(num_classes: int) -> keras.Sequential:
    """Build a lightweight 3-layer CNN (Conv2D -> MaxPooling -> Dropout -> Dense)."""
    model = keras.Sequential(
        [
            layers.InputLayer(shape=(28, 28, 1), name="input_1"),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv2d_1"),
            layers.MaxPooling2D(pool_size=(2, 2), name="max_pooling2d_1"),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2d_2"),
            layers.MaxPooling2D(pool_size=(2, 2), name="max_pooling2d_2"),
            layers.Conv2D(96, (3, 3), padding="same", activation="relu", name="conv2d_3"),
            layers.MaxPooling2D(pool_size=(2, 2), name="max_pooling2d_3"),
            layers.Flatten(name="flatten_1"),
            layers.Dropout(0.3, name="dropout_1"),
            layers.Dense(128, activation="relu", name="dense_1"),
            layers.Dropout(0.25, name="dropout_2"),
            layers.Dense(num_classes, activation="softmax", name="dense_2"),
        ],
        name="quickdraw_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _keras2_layer_config(layer: keras.layers.Layer) -> dict:
    """Convert a Keras 2/3 layer into a strict TF.js v4.22.0 LayersModel config dict."""
    if isinstance(layer, layers.Conv2D):
        return {
            "class_name": "Conv2D",
            "config": {
                "name": layer.name,
                "trainable": True,
                "dtype": "float32",
                "filters": int(layer.filters),
                "kernel_size": list(layer.kernel_size),
                "strides": list(layer.strides),
                "padding": layer.padding,
                "data_format": layer.data_format,
                "dilation_rate": list(layer.dilation_rate),
                "groups": int(getattr(layer, "groups", 1)),
                "activation": keras.activations.serialize(layer.activation),
                "use_bias": bool(layer.use_bias),
                "kernel_initializer": {
                    "class_name": "GlorotUniform",
                    "config": {"seed": None},
                },
                "bias_initializer": {"class_name": "Zeros", "config": {}},
                "kernel_regularizer": None,
                "bias_regularizer": None,
                "activity_regularizer": None,
                "kernel_constraint": None,
                "bias_constraint": None,
            },
        }
    if isinstance(layer, layers.MaxPooling2D):
        return {
            "class_name": "MaxPooling2D",
            "config": {
                "name": layer.name,
                "trainable": True,
                "dtype": "float32",
                "pool_size": list(layer.pool_size),
                "padding": layer.padding,
                "strides": list(layer.strides),
                "data_format": layer.data_format,
            },
        }
    if isinstance(layer, layers.Flatten):
        return {
            "class_name": "Flatten",
            "config": {
                "name": layer.name,
                "trainable": True,
                "dtype": "float32",
                "data_format": layer.data_format,
            },
        }
    if isinstance(layer, layers.Dropout):
        return {
            "class_name": "Dropout",
            "config": {
                "name": layer.name,
                "trainable": True,
                "dtype": "float32",
                "rate": float(layer.rate),
                "noise_shape": None,
                "seed": None,
            },
        }
    if isinstance(layer, layers.Dense):
        return {
            "class_name": "Dense",
            "config": {
                "name": layer.name,
                "trainable": True,
                "dtype": "float32",
                "units": int(layer.units),
                "activation": keras.activations.serialize(layer.activation),
                "use_bias": bool(layer.use_bias),
                "kernel_initializer": {
                    "class_name": "GlorotUniform",
                    "config": {"seed": None},
                },
                "bias_initializer": {"class_name": "Zeros", "config": {}},
                "kernel_regularizer": None,
                "bias_regularizer": None,
                "activity_regularizer": None,
                "kernel_constraint": None,
                "bias_constraint": None,
            },
        }
    raise TypeError(f"Unsupported layer type for TF.js export: {type(layer).__name__}")


def export_tfjs_layers_model(model: keras.Sequential, output_dir: Path) -> None:
    """Export a trained Keras Sequential model to TensorFlow.js LayersModel format
    (model.json + sharded float32 .bin files) fully compatible with @tensorflow/tfjs@4.22.0."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale shard files from previous runs
    for old_file in output_dir.glob("group1-shard*.bin"):
        old_file.unlink()

    tfjs_layers = [
        {
            "class_name": "InputLayer",
            "config": {
                "batch_input_shape": [None, 28, 28, 1],
                "dtype": "float32",
                "sparse": False,
                "ragged": False,
                "name": "input_1",
            },
        }
    ]

    weight_entries: list[dict] = []
    weight_chunks: list[bytes] = []

    for layer in model.layers:
        if isinstance(layer, layers.InputLayer):
            continue
        tfjs_layers.append(_keras2_layer_config(layer))

        for var in layer.weights:
            arr = np.asarray(var.numpy(), dtype=np.float32, order="C")
            # Normalize Keras 3 weight names (e.g. "kernel") to Keras 2 / TF.js format ("layer_name/kernel")
            raw_name = var.name.split(":")[0]
            if "/" in raw_name:
                tfjs_weight_name = raw_name
            else:
                tfjs_weight_name = f"{layer.name}/{raw_name}"

            weight_entries.append(
                {
                    "name": tfjs_weight_name,
                    "shape": [int(dim) for dim in arr.shape],
                    "dtype": "float32",
                }
            )
            weight_chunks.append(arr.tobytes(order="C"))

    all_weight_bytes = b"".join(weight_chunks)
    total_bytes = len(all_weight_bytes)
    num_shards = max(1, math.ceil(total_bytes / SHARD_SIZE_BYTES))
    shard_paths: list[str] = []

    for shard_idx in range(num_shards):
        start = shard_idx * SHARD_SIZE_BYTES
        end = min(start + SHARD_SIZE_BYTES, total_bytes)
        shard_name = f"group1-shard{shard_idx + 1}of{num_shards}.bin"
        (output_dir / shard_name).write_bytes(all_weight_bytes[start:end])
        shard_paths.append(shard_name)

    model_json = {
        "format": "layers-model",
        "generatedBy": f"keras v{keras.__version__}",
        "convertedBy": "TensorFlow.js LayersModel Exporter (compatible with TF.js v4.22.0)",
        "modelTopology": {
            "keras_version": "2.15.0",
            "backend": "tensorflow",
            "model_config": {
                "class_name": "Sequential",
                "config": {
                    "name": model.name,
                    "layers": tfjs_layers,
                },
            },
        },
        "weightsManifest": [
            {
                "paths": shard_paths,
                "weights": weight_entries,
            }
        ],
    }

    model_json_path = output_dir / "model.json"
    model_json_path.write_text(json.dumps(model_json, indent=2), encoding="utf-8")

    print(
        f"Exported TF.js LayersModel to {output_dir} "
        f"({total_bytes / 1024:.1f} KB across {num_shards} shard(s))."
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Train Quick, Draw! CNN and export to TF.js")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=repo_root / "training" / "data",
        help="Directory to cache downloaded Quick, Draw! .npy files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "web" / "model",
        help="Directory for exported TF.js model.json and .bin shards",
    )
    parser.add_argument(
        "--classes-path",
        type=Path,
        default=repo_root / "web" / "classes.json",
        help="Output path for ordered classes.json",
    )
    parser.add_argument("--samples", type=int, default=10000, help="Samples per class (default: 10000)")
    parser.add_argument("--epochs", type=int, default=12, help="Training epochs (default: 12)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    print(f"TensorFlow {tf.__version__} | Keras {keras.__version__}")
    print(f"Classes ({len(CLASSES)}): {', '.join(CLASSES)}")

    paths = download_all_classes(CLASSES, args.data_dir, samples_per_class=args.samples)
    print(f"Loading {args.samples} samples per class...")
    x_train, y_train, x_val, y_val = load_dataset(
        CLASSES, paths, samples_per_class=args.samples, seed=args.seed
    )
    print(f"Dataset ready: train={x_train.shape}, val={x_val.shape}")

    train_ds, val_ds = make_datasets(
        x_train, y_train, x_val, y_val, batch_size=args.batch_size, seed=args.seed
    )

    model = build_model(num_classes=len(CLASSES))
    model.summary()

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print(f"Training for up to {args.epochs} epochs (batch_size={args.batch_size}) with augmentation...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"Final validation accuracy: {val_acc * 100:.2f}% (val_loss={val_loss:.4f})")

    export_tfjs_layers_model(model, args.output_dir)

    args.classes_path.parent.mkdir(parents=True, exist_ok=True)
    args.classes_path.write_text(json.dumps(CLASSES, indent=2) + "\n", encoding="utf-8")
    print(f"Saved ordered class list to {args.classes_path}")

    # Save a quick sanity-check reference sample (first validation image + top prediction)
    sample_idx = 0
    sample_pred = model.predict(x_val[sample_idx : sample_idx + 1], verbose=0)[0]
    top_idx = int(np.argmax(sample_pred))
    print(
        f"Sanity check — true: {CLASSES[int(y_val[sample_idx])]}, "
        f"pred: {CLASSES[top_idx]} ({sample_pred[top_idx] * 100:.1f}%)"
    )


if __name__ == "__main__":
    main()
