import gzip
import logging
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras"))

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import get_file
from tensorflow.keras.utils import to_categorical

CLASS_LABELS = {
    0: "T-shirt/top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot",
}

MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
MODEL_PATH = MODEL_DIR / "fashion_mnist_cnn.h5"
DATA_CACHE_DIR = PROJECT_ROOT / ".keras"
FASHION_MNIST_BASE_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


def _download_dataset_file(filename: str) -> Path:
    return Path(
        get_file(
            fname=filename,
            origin=f"{FASHION_MNIST_BASE_URL}{filename}",
            cache_dir=str(DATA_CACHE_DIR),
            cache_subdir="datasets/fashion-mnist",
        )
    )


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as file:
        data = np.frombuffer(file.read(), dtype=np.uint8, offset=16)
    return data.reshape(-1, 28, 28)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as file:
        return np.frombuffer(file.read(), dtype=np.uint8, offset=8)


def load_fashion_mnist() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    logger.info("Loading Fashion-MNIST dataset into %s", DATA_CACHE_DIR)
    train_images = _download_dataset_file("train-images-idx3-ubyte.gz")
    train_labels = _download_dataset_file("train-labels-idx1-ubyte.gz")
    test_images = _download_dataset_file("t10k-images-idx3-ubyte.gz")
    test_labels = _download_dataset_file("t10k-labels-idx1-ubyte.gz")

    return (
        (_read_idx_images(train_images), _read_idx_labels(train_labels)),
        (_read_idx_images(test_images), _read_idx_labels(test_labels)),
    )


def load_and_preprocess_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    y_train = to_categorical(y_train, num_classes=10)
    y_test = to_categorical(y_test, num_classes=10)

    return x_train, y_train, x_test, y_test


def build_model() -> models.Sequential:
    model = models.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.30),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.40),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.50),
            layers.Dense(10, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    matrix = confusion_matrix(y_true, y_pred)
    labels = [CLASS_LABELS[index] for index in range(10)]

    plt.figure(figsize=(11, 9))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Fashion-MNIST Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(output_path, dpi=160)
    plt.close()
    logger.info("Saved confusion matrix to %s", output_path)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    x_train, y_train, x_test, y_test = load_and_preprocess_data()
    model = build_model()
    model.summary(print_fn=logger.info)

    callbacks = [
        ModelCheckpoint(str(MODEL_PATH), monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]

    logger.info("Training CNN model")
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=25,
        batch_size=128,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    logger.info("Test loss: %.4f", test_loss)
    logger.info("Test accuracy: %.4f", test_accuracy)

    model.save(str(MODEL_PATH))
    logger.info("Saved trained model to %s", MODEL_PATH)

    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    report = classification_report(
        y_true,
        y_pred,
        target_names=[CLASS_LABELS[index] for index in range(10)],
    )
    report_path = OUTPUT_DIR / "classification_report.txt"
    report_path.write_text(report, encoding="utf-8")
    logger.info("Saved classification report to %s", report_path)
    logger.info("\n%s", report)

    plot_confusion_matrix(y_true, y_pred)

    history_path = OUTPUT_DIR / "training_history.npy"
    np.save(history_path, history.history)
    logger.info("Saved training history to %s", history_path)


if __name__ == "__main__":
    main()
