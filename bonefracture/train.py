"""Training entry point: trains the selected model and saves the best checkpoint."""
import argparse
from pathlib import Path

from tensorflow import keras

from .config import Config
from .model import build_custom_cnn, build_transfer_model, fine_tune
from .preprocessing import build_generators


def train(config: Config):
    train_gen, val_gen = build_generators(config.data_dir, config)
    if config.backbone == "custom":
        model = build_custom_cnn(config)
        base_name = None
    else:
        model = build_transfer_model(config.backbone, config)
        base_name = {"densenet121": "densenet121", "resnet50": "conv5_block3_out",
                     "efficientnetb0": "efficientnetb0"}[config.backbone]
    config.model_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(config.model_path), monitor="val_accuracy",
                                        save_best_only=True, mode="max"),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        keras.callbacks.CSVLogger("training_log.csv"),
    ]
    history = model.fit(train_gen, validation_data=val_gen,
                        epochs=config.epochs, callbacks=callbacks)
    if base_name:
        model = fine_tune(model, base_name, config)
        history_ft = model.fit(train_gen, validation_data=val_gen,
                               epochs=config.epochs // 2, callbacks=callbacks)
        return model, (history, history_ft)
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the fracture identification model")
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--backbone", default="densenet121",
                        choices=["densenet121", "resnet50", "efficientnetb0", "custom"])
    args = parser.parse_args()
    cfg = Config(data_dir=Path(args.data), epochs=args.epochs, backbone=args.backbone)
    train(cfg)
