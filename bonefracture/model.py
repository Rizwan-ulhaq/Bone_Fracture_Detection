"""Model definitions: custom CNN baseline and transfer-learning backbones."""
from tensorflow import keras
from tensorflow.keras import layers

from .config import DEFAULT


def build_custom_cnn(config=DEFAULT) -> keras.Model:
    """CNN trained from scratch, used as the baseline for comparison."""
    inputs = keras.Input(shape=(*config.image_size, config.channels))
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    for filters in (64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(config.dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs, name="custom_cnn")
    model.compile(optimizer=keras.optimizers.Adam(config.learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_transfer_model(backbone="densenet121", config=DEFAULT) -> keras.Model:
    """Transfer-learning model with a frozen backbone and a trained head."""
    base_cls = {"densenet121": keras.applications.DenseNet121,
                "resnet50": keras.applications.ResNet50,
                "efficientnetb0": keras.applications.EfficientNetB0}[backbone]
    base = base_cls(weights="imagenet", include_top=False,
                    input_shape=(*config.image_size, config.channels))
    base.trainable = False
    inputs = keras.Input(shape=(*config.image_size, config.channels))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(config.dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs, name=f"{backbone}_fracture")
    model.compile(optimizer=keras.optimizers.Adam(config.learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def fine_tune(model: keras.Model, base_layer_name: str, config=DEFAULT) -> keras.Model:
    """Unfreeze the top of the backbone and recompile with a lower rate."""
    base = model.get_layer(base_layer_name)
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(config.fine_tune_learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model
