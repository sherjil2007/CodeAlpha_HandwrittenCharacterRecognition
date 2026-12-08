"""
dataset_loader.py - load MNIST or EMNIST images and labels.

  MNIST          70,000 digits 0-9. Loaded through Keras (small automatic download).
  EMNIST         extra characters (letters, and digits again) from the NIST database.
                 The files are large (about 560 MB zip), so download them once with:
                     python dataset_loader.py --download emnist_balanced

Image format everywhere: uint8 array (n, 28, 28), pixel 0 = black background,
255 = white ink - the MNIST convention.

EMNIST note: the original EMNIST files store every image rotated/flipped
(transposed) compared with MNIST. We transpose them back while loading so that
upright handwriting looks upright.
"""

import argparse
import gzip
import struct
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

from src.config import DATASETS, EMNIST_DIR, EMNIST_ZIP_URL, IMAGE_SIZE


@dataclass
class HandwritingDataset:
    """Images and labels of one dataset, already split into train and test."""

    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    class_names: List[str]


class DatasetNotFoundError(FileNotFoundError):
    """Raised when dataset files are missing; the message explains how to get them."""


# ------------------------------------------------------------ IDX reader
def read_idx(path: Path) -> np.ndarray:
    """Read an (optionally gzip-compressed) IDX file - the format MNIST/EMNIST use."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as handle:
        zero1, zero2, dtype_code, n_dims = struct.unpack(">BBBB", handle.read(4))
        if zero1 != 0 or zero2 != 0 or dtype_code != 0x08:
            raise ValueError(f"{Path(path).name} is not a valid unsigned-byte IDX file.")
        shape = struct.unpack(">" + "I" * n_dims, handle.read(4 * n_dims))
        data = np.frombuffer(handle.read(), dtype=np.uint8)
    if data.size != int(np.prod(shape)):
        raise ValueError(f"{Path(path).name} is truncated or corrupted.")
    return data.reshape(shape)


# -------------------------------------------------------------- MNIST
def load_mnist() -> HandwritingDataset:
    """MNIST digits through Keras (downloads ~11 MB the first time)."""
    try:
        from tensorflow.keras.datasets import mnist

        (x_train, y_train), (x_test, y_test) = mnist.load_data()
    except ImportError as error:
        raise RuntimeError("TensorFlow is not installed. Run: pip install -r requirements.txt") from error
    except Exception as error:
        raise DatasetNotFoundError(
            f"MNIST could not be downloaded ({error}).\nCheck your internet connection and try again."
        ) from error
    return _make_dataset("mnist", x_train, y_train, x_test, y_test)


# ------------------------------------------------------------- EMNIST
def _emnist_paths(split: str):
    stem = f"emnist-{split}"
    return {
        "x_train": EMNIST_DIR / f"{stem}-train-images-idx3-ubyte.gz",
        "y_train": EMNIST_DIR / f"{stem}-train-labels-idx1-ubyte.gz",
        "x_test": EMNIST_DIR / f"{stem}-test-images-idx3-ubyte.gz",
        "y_test": EMNIST_DIR / f"{stem}-test-labels-idx1-ubyte.gz",
    }


def download_emnist(split: str) -> None:
    """Download the EMNIST zip from NIST (about 560 MB) and keep only the files for one split."""
    paths = _emnist_paths(split)
    wanted = {path.name: path for path in paths.values()}
    EMNIST_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = EMNIST_DIR / "emnist_gzip.zip"

    def progress(blocks, block_size, total):
        if total > 0:
            sys.stdout.write(f"\rDownloading EMNIST ... {min(100, blocks * block_size * 100 / total):5.1f}%")
            sys.stdout.flush()

    try:
        print(f"Downloading {EMNIST_ZIP_URL}")
        urllib.request.urlretrieve(EMNIST_ZIP_URL, zip_path, progress)
        print("\nExtracting the files needed for this split ...")
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.namelist():
                filename = Path(member).name
                if filename in wanted:
                    wanted[filename].write_bytes(archive.read(member))
        zip_path.unlink()
    except Exception as error:
        raise DatasetNotFoundError(
            f"Automatic EMNIST download failed: {error}\n"
            "Manual download: open https://www.nist.gov/itl/products-and-services/emnist-dataset, download the "
            f"'Matlab/Binary format' gzip.zip, and copy the four files named emnist-{split}-*-idx*-ubyte.gz into {EMNIST_DIR}"
        ) from error


def load_emnist(name: str) -> HandwritingDataset:
    """Load an EMNIST split (balanced or letters) from data/emnist/ and fix its orientation."""
    split = DATASETS[name]["emnist_split"]
    paths = _emnist_paths(split)
    missing = [path.name for path in paths.values() if not path.exists()]
    if missing:
        raise DatasetNotFoundError(
            f"EMNIST files not found in {EMNIST_DIR}: {missing}\n"
            f"Download them with:  python dataset_loader.py --download {name}"
        )
    try:
        x_train, y_train = read_idx(paths["x_train"]), read_idx(paths["y_train"])
        x_test, y_test = read_idx(paths["x_test"]), read_idx(paths["y_test"])
    except Exception as error:
        raise DatasetNotFoundError(f"An EMNIST file could not be read ({error}). Delete data/emnist and download again.") from error

    # Fix EMNIST orientation: swap height and width of every image
    x_train = np.transpose(x_train, (0, 2, 1))
    x_test = np.transpose(x_test, (0, 2, 1))

    if split == "letters":
        y_train, y_test = y_train.astype(int) - 1, y_test.astype(int) - 1   # letters are labelled 1-26 -> 0-25
    return _make_dataset(name, x_train, y_train, x_test, y_test)


# --------------------------------------------------------------- common
def _make_dataset(name, x_train, y_train, x_test, y_test) -> HandwritingDataset:
    """Check shapes and label ranges, then build the dataset object."""
    classes = DATASETS[name]["classes"]
    for part, images in (("train", x_train), ("test", x_test)):
        if images.ndim != 3 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"Unexpected {part} image shape {images.shape}.")
    y_train, y_test = np.asarray(y_train).astype(int), np.asarray(y_test).astype(int)
    if min(y_train.min(), y_test.min()) < 0 or max(y_train.max(), y_test.max()) >= len(classes):
        raise ValueError(f"Labels fall outside 0-{len(classes) - 1}: wrong dataset files for '{name}'?")
    return HandwritingDataset(name, x_train.astype(np.uint8), y_train, x_test.astype(np.uint8), y_test, list(classes))


def load_dataset(name: str) -> HandwritingDataset:
    """Load 'mnist', 'emnist_balanced' or 'emnist_letters'."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(DATASETS)}.")
    return load_mnist() if name == "mnist" else load_emnist(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download EMNIST files.")
    parser.add_argument("--download", choices=["emnist_balanced", "emnist_letters"], required=True)
    arguments = parser.parse_args()
    try:
        download_emnist(DATASETS[arguments.download]["emnist_split"])
        data = load_dataset(arguments.download)
        print(f"OK: {len(data.x_train)} training and {len(data.x_test)} test images, {len(data.class_names)} classes.")
    except (DatasetNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        sys.exit(1)
