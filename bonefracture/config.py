"""Configuration for data, model and training settings."""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    image_size: tuple = (224, 224)
    channels: int = 3
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 1e-4
    fine_tune_learning_rate: float = 1e-5
    classes: tuple = ("normal", "fractured")
    seed: int = 42
    data_dir: Path = Path("data")
    model_path: Path = Path("models/best_model.h5")
    backbone: str = "densenet121"
    dropout: float = 0.4
    augmentation: dict = field(default_factory=lambda: {
        "rotation_range": 15,
        "width_shift_range": 0.08,
        "height_shift_range": 0.08,
        "zoom_range": 0.12,
        "horizontal_flip": True,
        "brightness_range": (0.9, 1.1),
    })


DEFAULT = Config()
