import io
import logging

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)


def _center_on_square(image: Image.Image, fill: int = 0) -> Image.Image:
    """Center a grayscale image on a square canvas before resizing."""
    width, height = image.size
    side = max(width, height)
    square = Image.new("L", (side, side), fill)
    offset = ((side - width) // 2, (side - height) // 2)
    square.paste(image, offset)
    return square


def _border_median(array: np.ndarray) -> float:
    border_width = max(2, min(array.shape) // 20)
    border = np.concatenate(
        [
            array[:border_width, :].ravel(),
            array[-border_width:, :].ravel(),
            array[:, :border_width].ravel(),
            array[:, -border_width:].ravel(),
        ]
    )
    return float(np.median(border))


def _border_pixels(array: np.ndarray) -> np.ndarray:
    border_width = max(2, min(array.shape[:2]) // 20)
    return np.concatenate(
        [
            array[:border_width, :, ...].reshape(-1, array.shape[-1]),
            array[-border_width:, :, ...].reshape(-1, array.shape[-1]),
            array[:, :border_width, ...].reshape(-1, array.shape[-1]),
            array[:, -border_width:, ...].reshape(-1, array.shape[-1]),
        ],
        axis=0,
    )


def _product_map(image: Image.Image) -> Image.Image:
    """
    Convert a real-world product photo into a Fashion-MNIST-like object map.

    Instead of trusting the raw grayscale values, compare each pixel with the
    image border, which usually represents the background. This preserves dark
    boots on light backgrounds, colored coats on plain backgrounds, and some
    white shoes through edge contrast.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    gray = np.asarray(image.convert("L"), dtype=np.float32)

    background_rgb = np.median(_border_pixels(rgb), axis=0)
    background_gray = _border_median(gray)

    color_distance = np.sqrt(np.mean((rgb - background_rgb) ** 2, axis=2))
    gray_distance = np.abs(gray - background_gray)

    grad_x = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    grad_y = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edge_distance = grad_x + grad_y

    product = np.maximum.reduce([color_distance, gray_distance, edge_distance * 1.7])
    high = np.percentile(product, 99)
    if high > 0:
        product = np.clip(product / high * 255.0, 0, 255)

    return Image.fromarray(product.astype(np.uint8), mode="L")


def _crop_foreground(image: Image.Image) -> Image.Image:
    """
    Crop around the visible product so the 28x28 model input is mostly object.

    After background normalization, Fashion-MNIST-like images should have a
    dark background with a brighter product. We use an adaptive threshold and
    keep a little padding so shoes, boots, and clothing do not get clipped.
    """
    array = np.asarray(image, dtype=np.uint8)
    threshold = max(18, int(array.mean() + 0.25 * array.std()))
    mask = array > threshold

    if mask.mean() < 0.01:
        return image

    ys, xs = np.where(mask)
    left, right = int(xs.min()), int(xs.max())
    top, bottom = int(ys.min()), int(ys.max())

    width = right - left + 1
    height = bottom - top + 1
    padding = int(max(width, height) * 0.18)

    left = max(0, left - padding)
    top = max(0, top - padding)
    right = min(image.width - 1, right + padding)
    bottom = min(image.height - 1, bottom + padding)

    return image.crop((left, top, right + 1, bottom + 1))


def _prepare_model_image(image: Image.Image) -> np.ndarray:
    image = ImageOps.autocontrast(image)
    image = _crop_foreground(image)
    image = _center_on_square(image, fill=0)
    image = image.resize((28, 28), Image.Resampling.LANCZOS)
    image = ImageOps.autocontrast(image)
    return np.asarray(image, dtype=np.float32) / 255.0


def _silhouette_variant(image: Image.Image) -> Image.Image:
    array = np.asarray(image, dtype=np.uint8)
    threshold = max(22, int(array.mean() + 0.2 * array.std()))
    silhouette = np.where(array > threshold, 255, 0).astype(np.uint8)
    return Image.fromarray(silhouette, mode="L")


def _legacy_grayscale_variant(image: Image.Image) -> Image.Image:
    grayscale = ImageOps.autocontrast(image.convert("L"))
    if _border_median(np.asarray(grayscale, dtype=np.float32)) > 127:
        grayscale = ImageOps.invert(grayscale)
    return ImageOps.autocontrast(grayscale)


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Convert an uploaded image into the Fashion-MNIST model input shape.

    Fashion-MNIST images are 28x28 grayscale with bright clothing on a dark
    background. Uploaded photos are converted into that style by detecting
    pixels that differ from the image border/background, cropping around the
    product, square-padding, resizing, and normalizing.
    """
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc

    product_map = ImageOps.autocontrast(_product_map(image))
    variants = [
        product_map,
        _silhouette_variant(product_map),
        _legacy_grayscale_variant(image),
    ]

    array = np.stack([_prepare_model_image(variant) for variant in variants], axis=0)
    array = array.reshape(len(variants), 28, 28, 1)

    logger.debug("Preprocessed image shape=%s min=%.4f max=%.4f", array.shape, array.min(), array.max())
    return array


def format_probabilities(probabilities: np.ndarray, labels: dict[int, str]) -> list[dict[str, float | str]]:
    scores = probabilities.astype(float).tolist()
    return [
        {"label": labels[index], "confidence": round(score, 6)}
        for index, score in sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
    ]
