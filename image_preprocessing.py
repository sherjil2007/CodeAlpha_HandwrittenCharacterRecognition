"""
image_preprocessing.py - turn ANY uploaded or drawn picture into a CNN input.

MNIST and EMNIST images look like this: a white character on a black
background, scaled to fit a 20 x 20 box and centred inside a 28 x 28 image.
A photo of black ink on white paper looks very different, so we convert it to
the same style. Steps:

  1. load + validate      reject empty / corrupted / tiny / huge / unsupported files
  2. orientation          apply the camera's EXIF rotation, flatten transparency
  3. grayscale            one channel
  4. background           if the background is light, invert (white ink on black)
  5. blank check          reject images with no visible character
  6. contrast + threshold (Otsu) find where the ink is; tiny noise is removed
  7. crop + resize        crop to the ink, scale the longer side to ~20 px (aspect kept;
                          the exact size is measured from the training dataset)
  8. centre               place in 28 x 28 so the centre of mass is at the middle
  9. normalise            0-255 -> 0.0-1.0, shape (1, 28, 28, 1)   [shared with training]

We deliberately do NOT blur, rotate or distort the character.
"""

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import (
    CHARACTER_BOX,
    IMAGE_SIZE,
    MAX_IMAGE_SIDE,
    MAX_UPLOAD_MB,
    MIN_IMAGE_SIDE,
)
from src.preprocessing import to_model_input

ImageSource = Union[bytes, bytearray, str, Path, Image.Image, np.ndarray]
ALLOWED_FORMATS = {"PNG", "JPEG"}


class ImageValidationError(ValueError):
    """Raised with a friendly message when an image cannot be used."""


@dataclass
class PreprocessResult:
    """Everything the app needs after preprocessing one image."""

    model_input: np.ndarray            # (1, 28, 28, 1) float32 in 0-1
    image28: np.ndarray                # (28, 28) uint8, what the CNN "sees"
    inverted: bool                     # True if a light background was inverted
    notes: List[str] = field(default_factory=list)   # warnings for the user


# ----------------------------------------------------------------- loading
def load_image(source: ImageSource, check_format: bool = True) -> Image.Image:
    """Open an image from bytes, a path, a PIL image or a NumPy array, with validation."""
    if isinstance(source, Image.Image):
        image = source
    elif isinstance(source, np.ndarray):
        if source.ndim not in (2, 3) or source.size == 0:
            raise ImageValidationError("The drawing is empty.")
        image = Image.fromarray(source.astype(np.uint8))
    else:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise ImageValidationError(f"Image file not found: {path}")
            data = path.read_bytes()
        else:
            data = bytes(source)
        if len(data) == 0:
            raise ImageValidationError("The file is empty (0 bytes).")
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise ImageValidationError(f"The file is larger than {MAX_UPLOAD_MB} MB.")
        try:
            image = Image.open(io.BytesIO(data))
            image_format = image.format
            image.load()                      # forces full decoding -> catches truncated files
        except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError, ValueError):
            raise ImageValidationError("The file is not a valid, readable image (it may be corrupted).") from None
        if check_format and image_format not in ALLOWED_FORMATS:
            raise ImageValidationError("Unsupported image type. Please upload a PNG, JPG or JPEG image.")

    width, height = image.size
    if min(width, height) < MIN_IMAGE_SIDE:
        raise ImageValidationError(f"The image is too small ({width} x {height} px). Use at least {MIN_IMAGE_SIDE} px per side.")
    if max(width, height) > MAX_IMAGE_SIDE:
        raise ImageValidationError(f"The image is too large ({width} x {height} px). Use at most {MAX_IMAGE_SIDE} px per side.")
    return image


def to_gray_array(image: Image.Image) -> np.ndarray:
    """Fix camera rotation, flatten transparency onto white, and convert to grayscale uint8."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba)
    return np.array(image.convert("L"), dtype=np.uint8)


# ---------------------------------------------------------------- helpers
def otsu_threshold(gray: np.ndarray) -> int:
    """Otsu's method: the gray level that best separates ink from background."""
    histogram = np.bincount(gray.ravel(), minlength=256).astype(float)
    total = histogram.sum()
    levels = np.arange(256)
    sum_all = (levels * histogram).sum()
    weight_bg, sum_bg, best_threshold, best_variance = 0.0, 0.0, 0, -1.0
    for level in range(256):
        weight_bg += histogram[level]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += level * histogram[level]
        mean_bg, mean_fg = sum_bg / weight_bg, (sum_all - sum_bg) / weight_fg
        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance > best_variance:
            best_variance, best_threshold = variance, level
    return best_threshold


def _border_median(gray: np.ndarray) -> float:
    """Typical brightness of the picture's outer edge (= the background)."""
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    return float(np.median(border))


def _center_in_canvas(character: np.ndarray) -> np.ndarray:
    """Place the character in a 28 x 28 black image so its centre of mass sits in the middle."""
    height, width = character.shape
    mass = character.astype(float)
    total = mass.sum()
    rows, cols = np.indices(character.shape)
    center_row = (rows * mass).sum() / total
    center_col = (cols * mass).sum() / total

    top = int(round(IMAGE_SIZE / 2 - center_row))
    left = int(round(IMAGE_SIZE / 2 - center_col))
    top = min(max(top, 0), IMAGE_SIZE - height)      # keep it inside the image
    left = min(max(left, 0), IMAGE_SIZE - width)

    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    canvas[top:top + height, left:left + width] = character
    return canvas


# ------------------------------------------------------------ main pipeline
def preprocess_gray(gray: np.ndarray, character_box: int = CHARACTER_BOX) -> PreprocessResult:
    """
    Run steps 4-9 on a grayscale uint8 picture.

    character_box: size (pixels) the character's longer side is scaled to. Training measures the
    typical value of the real dataset (about 20 for MNIST) and stores it with the model.
    """
    notes: List[str] = []

    # 4. MNIST has white ink on a black background; flip light backgrounds
    inverted = _border_median(gray) > 127
    work = 255 - gray if inverted else gray.copy()

    # 5. blank-image check
    low, high = int(work.min()), int(work.max())
    if high - low < 40:
        raise ImageValidationError("No visible character was found - the image looks blank or has very low contrast.")

    # 6. stretch contrast to the full 0-255 range, then find the ink with Otsu
    work = ((work.astype(float) - low) / (high - low) * 255).astype(np.uint8)
    threshold = otsu_threshold(work)
    ink = work > threshold
    if ink.sum() < 8:
        raise ImageValidationError("No visible character was found in the image.")

    # 7. crop to the ink; remove faint background noise but keep the stroke's gray levels
    rows, cols = np.where(ink)
    cropped = work[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    cropped = np.where(cropped > threshold * 0.5, cropped, 0).astype(np.uint8)

    height, width = cropped.shape
    ratio = max(height, width) / max(1, min(height, width))
    if ratio > 3.5:
        notes.append("The writing is very wide or tall. This model reads ONE character at a time.")
    if ink.mean() > 0.6:
        notes.append("Most of the image is 'ink'. Check that the character is dark on a plain light background.")

    # scale the longer side to character_box pixels, keeping the aspect ratio
    scale = character_box / max(height, width)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = np.array(Image.fromarray(cropped).resize(new_size, Image.LANCZOS), dtype=np.uint8)

    # 8. centre by centre of mass inside the 28 x 28 image
    image28 = _center_in_canvas(resized)

    # 9. normalise (shared with training)
    return PreprocessResult(model_input=to_model_input(image28), image28=image28, inverted=inverted, notes=notes)


def preprocess_image(source: ImageSource, check_format: bool = True, character_box: int = CHARACTER_BOX) -> PreprocessResult:
    """Full pipeline for an upload (bytes/path/PIL) or a drawing (NumPy array)."""
    gray = to_gray_array(load_image(source, check_format=check_format))
    return preprocess_gray(gray, character_box)


def preprocess_canvas(rgba_array: np.ndarray, character_box: int = CHARACTER_BOX) -> PreprocessResult:
    """Pipeline for the drawing canvas (RGBA NumPy array)."""
    if rgba_array is None:
        raise ImageValidationError("Please draw a character first.")
    try:
        return preprocess_image(rgba_array, check_format=False, character_box=character_box)
    except ImageValidationError as error:
        if "blank" in str(error) or "No visible" in str(error):
            raise ImageValidationError("The canvas is empty. Draw a character with the mouse first.") from None
        raise
