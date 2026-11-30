"""X-ray preprocessing: CLAHE contrast enhancement, resizing and dataset loading."""
import cv2
import numpy as np
from pathlib import Path

from .config import DEFAULT


def apply_clahe(gray: np.ndarray) -> np.ndarray:
    """Enhance local contrast of a grayscale X-ray with CLAHE."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def load_xray(path, image_size=DEFAULT.image_size) -> np.ndarray:
    """Read one X-ray, enhance contrast and return a normalised RGB array."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Could not read image: {path}")
    gray = apply_clahe(gray)
    gray = cv2.resize(gray, image_size)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return (rgb.astype("float32") / 255.0)


def preprocess_array(image: np.ndarray, image_size=DEFAULT.image_size) -> np.ndarray:
    """Preprocess an in-memory image (used by the Flask app for uploads)."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    gray = apply_clahe(gray)
    gray = cv2.resize(gray, image_size)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return (rgb.astype("float32") / 255.0)[np.newaxis, ...]


def build_generators(data_dir, config=DEFAULT):
    """Create training and validation generators with augmentation."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_gen = ImageDataGenerator(rescale=1.0 / 255, **config.augmentation)
    val_gen = ImageDataGenerator(rescale=1.0 / 255)
    common = dict(target_size=config.image_size, batch_size=config.batch_size,
                  class_mode="binary", seed=config.seed)
    train = train_gen.flow_from_directory(Path(data_dir) / "train", shuffle=True, **common)
    val = val_gen.flow_from_directory(Path(data_dir) / "val", shuffle=False, **common)
    return train, val
