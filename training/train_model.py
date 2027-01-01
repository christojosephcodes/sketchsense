"""Train a lightweight 4-block 64x64 CNN on Google Quick, Draw! simplified .ndjson
vector stroke data (44 classes) and export it to TensorFlow.js LayersModel format.

Usage:
    python training/train_model.py
    python training/train_model.py --data-dir /path/to/cache --epochs 15 --samples 6000
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    from PIL import Image, ImageDraw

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
    "airplane",
    "book",
    "butterfly",
    "camera",
    "cup",
    "diamond",
    "eyeglasses",
    "hamburger",
    "hat",
    "headphones",
    "ice cream",
    "laptop",
    "leaf",
    "lightning",
    "moon",
    "mountain",
    "mushroom",
    "pizza",
    "sailboat",
    "scissors",
    "smiley face",
    "sword",
    "tree",
    "wristwatch",
    "cactus",
    "castle",
    "cake",
    "tent",
    "spider",
]

GCS_SIMPLIFIED_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified"
IMG_SIZE = 64
PADDING_PX = 4
SUPERSAMPLE = 2  # Render at 128x128 with 5px stroke -> downscale to 64x64 (~2.5px AA stroke)
STROKE_WIDTH_HI = 5
SHARD_SIZE_BYTES = 4 * 1024 * 1024  # 4 MB standard TF.js shard size


def rasterize_drawing(drawing: list[list[list[float]]]) -> np.ndarray:
    """Rasterize Quick, Draw! simplified vector strokes (0..255 coords) onto a
    64x64 grayscale uint8 image (white strokes on black background, ~4px padding,
    antialiased ~2.5px stroke width)."""
    hi_size = IMG_SIZE * SUPERSAMPLE
    hi_pad = PADDING_PX * SUPERSAMPLE
    inner = hi_size - 2 * hi_pad

    # Compute tight bounding box across all stroke points so drawings are centered
    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")

    for stroke in drawing:
        if len(stroke) < 2 or not stroke[0] or not stroke[1]:
            continue
        xs, ys = stroke[0], stroke[1]
        for x in xs:
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
        for y in ys:
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y

    if not math.isfinite(min_x) or not math.isfinite(min_y):
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    width = max(max_x - min_x, 1.0)
    height = max(max_y - min_y, 1.0)
    scale = inner / max(width, height)
    offset_x = hi_pad + (inner - width * scale) / 2.0
    offset_y = hi_pad + (inner - height * scale) / 2.0

    radius = STROKE_WIDTH_HI // 2

    if HAS_CV2:
        canvas = np.zeros((hi_size, hi_size), dtype=np.uint8)
        for stroke in drawing:
            if len(stroke) < 2 or not stroke[0] or not stroke[1]:
                continue
            xs, ys = stroke[0], stroke[1]
            n_pts = min(len(xs), len(ys))
            if n_pts == 0:
                continue
            pts = np.empty((n_pts, 2), dtype=np.int32)
            for i in range(n_pts):
                pts[i, 0] = int(round((xs[i] - min_x) * scale + offset_x))
                pts[i, 1] = int(round((ys[i] - min_y) * scale + offset_y))

            if n_pts == 1:
                cv2.circle(canvas, (int(pts[0, 0]), int(pts[0, 1])), radius, 255, -1, lineType=cv2.LINE_AA)
            else:
                cv2.polylines(
                    canvas,
                    [pts],
                    isClosed=False,
                    color=255,
                    thickness=STROKE_WIDTH_HI,
                    lineType=cv2.LINE_AA,
                )
        return cv2.resize(canvas, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    # Pillow fallback with 2x supersampling + LANCZOS antialiasing
    img = Image.new("L", (hi_size, hi_size), 0)
    draw = ImageDraw.Draw(img)
    for stroke in drawing:
        if len(stroke) < 2 or not stroke[0] or not stroke[1]:
            continue
        xs, ys = stroke[0], stroke[1]
        n_pts = min(len(xs), len(ys))
        if n_pts == 0:
            continue
        pts = [
            (
                (xs[i] - min_x) * scale + offset_x,
                (ys[i] - min_y) * scale + offset_y,
            )
            for i in range(n_pts)
        ]
        if n_pts == 1:
            x0, y0 = pts[0]
            draw.ellipse((x0 - radius, y0 - radius, x0 + radius, y0 + radius), fill=255)
        else:
            draw.line(pts, fill=255, width=STROKE_WIDTH_HI, joint="curve")
            for x0, y0 in (pts[0], pts[-1]):
                draw.ellipse((x0 - radius, y0 - radius, x0 + radius, y0 + radius), fill=255)

    resized = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def _cache_filename(class_name: str) -> str:
    return f"{class_name.replace(' ', '_')}_{IMG_SIZE}.npy"


def fetch_class_samples(class_name: str, data_dir: Path, samples_per_class: int) -> Path:
    """Stream simplified .ndjson for one class from GCS, stop as soon as
    `samples_per_class` drawings with `recognized == True` are collected,
    rasterize them to 64x64 uint8, and cache as a compact .npy file."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / _cache_filename(class_name)

    if cache_path.exists() and cache_path.stat().st_size > 0:
        existing = np.load(cache_path, mmap_mode="r")
        if existing.shape[0] >= samples_per_class and existing.shape[1:] == (IMG_SIZE, IMG_SIZE):
            return cache_path

    url = f"{GCS_SIMPLIFIED_URL}/{urllib.parse.quote(class_name)}.ndjson"
    req = urllib.request.Request(url, headers={"User-Agent": "sketchsense-trainer/2.0"})

    images = np.zeros((samples_per_class, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    collected = 0

    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            if not raw_line:
                continue
            record = json.loads(raw_line)
            if not record.get("recognized", False):
                continue
            drawing = record.get("drawing")
            if not drawing:
                continue

            images[collected] = rasterize_drawing(drawing)
            collected += 1
            if collected >= samples_per_class:
                break

    if collected < samples_per_class:
        raise ValueError(
            f"Class '{class_name}' only yielded {collected} recognized drawings, need {samples_per_class}."
        )

    tmp_path = data_dir / f"{_cache_filename(class_name)}.part"
    with open(tmp_path, "wb") as out_f:
        np.save(out_f, images)
    tmp_path.replace(cache_path)
    return cache_path


def fetch_all_classes(
    classes: list[str],
    data_dir: Path,
    samples_per_class: int,
    max_workers: int = 6,
) -> dict[str, Path]:
    """Stream and rasterize all classes in parallel."""
    backend = "OpenCV" if HAS_CV2 else "Pillow"
    print(
        f"Streaming {len(classes)} Quick, Draw! simplified .ndjson classes "
        f"({samples_per_class} recognized samples each, {IMG_SIZE}x{IMG_SIZE} via {backend}) ..."
    )
    paths: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_cls = {
            executor.submit(fetch_class_samples, cls, data_dir, samples_per_class): cls
            for cls in classes
        }
        completed = 0
        for future in as_completed(future_to_cls):
            cls = future_to_cls[future]
            path = future.result()
            completed += 1
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"  [{completed:2d}/{len(classes)}] {cls:14s} ({size_mb:.1f} MB cached)")
            paths[cls] = path
    return paths


def load_dataset_uint8(
    classes: list[str],
    paths: dict[str, Path],
    samples_per_class: int,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load rasterized samples as compact uint8 arrays in RAM (pre-allocated &
    globally shuffled without extra float32 copies) and split 85% train / 15% val."""
    rng = np.random.default_rng(seed)
    val_count = int(samples_per_class * val_ratio)
    train_count = samples_per_class - val_count

    total_train = len(classes) * train_count
    total_val = len(classes) * val_count

    x_train = np.empty((total_train, IMG_SIZE, IMG_SIZE, 1), dtype=np.uint8)
    y_train = np.empty(total_train, dtype=np.int32)
    x_val = np.empty((total_val, IMG_SIZE, IMG_SIZE, 1), dtype=np.uint8)
    y_val = np.empty(total_val, dtype=np.int32)

    train_slots = rng.permutation(total_train)
    val_slots = rng.permutation(total_val)

    for class_idx, cls in enumerate(classes):
        arr = np.load(paths[cls], mmap_mode="r")
        if arr.shape[0] < samples_per_class:
            raise ValueError(
                f"Class '{cls}' only has {arr.shape[0]} cached samples, need {samples_per_class}."
            )
        subset = np.asarray(arr[:samples_per_class], dtype=np.uint8)
        perm = rng.permutation(samples_per_class)
        subset = subset[perm]

        tr_start = class_idx * train_count
        tr_idx = train_slots[tr_start : tr_start + train_count]
        x_train[tr_idx, :, :, 0] = subset[:train_count]
        y_train[tr_idx] = class_idx

        va_start = class_idx * val_count
        va_idx = val_slots[va_start : va_start + val_count]
        x_val[va_idx, :, :, 0] = subset[train_count:]
        y_val[va_idx] = class_idx

    return x_train, y_train, x_val, y_val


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
    """Build tf.data.Dataset pipelines that keep uint8 in RAM, normalize to float32 [0, 1]
    on-the-fly per batch, and apply light augmentation to training batches only."""
    augmentation = build_data_augmentation()
    autotune = tf.data.AUTOTUNE

    def preprocess_train(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        images = tf.cast(images, tf.float32) * (1.0 / 255.0)
        images = augmentation(images, training=True)
        return images, labels

    def preprocess_val(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        images = tf.cast(images, tf.float32) * (1.0 / 255.0)
        return images, labels

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(
            buffer_size=min(len(x_train), 20_000),
            seed=seed,
            reshuffle_each_iteration=True,
        )
        .batch(batch_size)
        .map(preprocess_train, num_parallel_calls=autotune)
        .prefetch(autotune)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(batch_size)
        .map(preprocess_val, num_parallel_calls=autotune)
        .prefetch(autotune)
    )

    return train_ds, val_ds


def build_model(num_classes: int) -> keras.Sequential:
    """Build a 4-block 64x64 CNN (Conv2D+MaxPooling x4 -> Flatten -> Dropout -> Dense)."""
    model = keras.Sequential(
        [
            layers.InputLayer(shape=(IMG_SIZE, IMG_SIZE, 1), name="input_1"),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv2d_1"),
            layers.MaxPooling2D(pool_size=(2, 2), name="max_pooling2d_1"),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2d_2"),
            layers.MaxPooling2D(pool_size=(2, 2), name="max_pooling2d_2"),
            layers.Conv2D(96, (3, 3), padding="same", activation="relu", name="conv2d_3"),
            layers.MaxPooling2D(pool_size=(2, 2), name="max_pooling2d_3"),
            layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv2d_4"),
            layers.MaxPooling2D(pool_size=(2, 2), name="max_pooling2d_4"),
            layers.Flatten(name="flatten_1"),
            layers.Dropout(0.3, name="dropout_1"),
            layers.Dense(256, activation="relu", name="dense_1"),
            layers.Dropout(0.25, name="dropout_2"),
            layers.Dense(num_classes, activation="softmax", name="dense_2"),
        ],
        name="sketchsense_cnn_v2",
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
                "batch_input_shape": [None, IMG_SIZE, IMG_SIZE, 1],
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
        f"({total_bytes / (1024 * 1024):.2f} MB across {num_shards} shard(s))."
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(
        description="Train SketchSense v2 (44-class 64x64 CNN) and export to TF.js"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=repo_root / "training" / "data",
        help="Directory to cache rasterized 64x64 Quick, Draw! .npy files",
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
    parser.add_argument("--samples", type=int, default=6000, help="Recognized samples per class (default: 6000)")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs (default: 15)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    print(f"TensorFlow {tf.__version__} | Keras {keras.__version__}")
    print(f"Classes ({len(CLASSES)}): {', '.join(CLASSES)}")

    paths = fetch_all_classes(CLASSES, args.data_dir, samples_per_class=args.samples)
    print(f"Loading {args.samples} samples per class into uint8 RAM arrays...")
    x_train, y_train, x_val, y_val = load_dataset_uint8(
        CLASSES, paths, samples_per_class=args.samples, seed=args.seed
    )
    ram_mb = (x_train.nbytes + x_val.nbytes) / (1024 * 1024)
    print(f"Dataset ready: train={x_train.shape}, val={x_val.shape} (uint8 RAM: {ram_mb:.1f} MB)")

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
    model.fit(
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
    print(f"Saved ordered class list ({len(CLASSES)} classes) to {args.classes_path}")

    # Sanity-check prediction on first validation image
    sample_img = x_val[0:1].astype(np.float32) / 255.0
    sample_pred = model.predict(sample_img, verbose=0)[0]
    top_idx = int(np.argmax(sample_pred))
    print(
        f"Sanity check — true: {CLASSES[int(y_val[0])]}, "
        f"pred: {CLASSES[top_idx]} ({sample_pred[top_idx] * 100:.1f}%)"
    )


if __name__ == "__main__":
    main()
