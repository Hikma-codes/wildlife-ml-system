import json
from pathlib import Path

import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from src.config import IMAGE_SIZE


def create_model(num_classes):
    """
    Create a wildlife image classification model
    using MobileNetV2 transfer learning.
    """

    base_model = MobileNetV2(
        input_shape=(
            IMAGE_SIZE,
            IMAGE_SIZE,
            3,
        ),
        include_top=False,
        weights="imagenet",
    )

    base_model.trainable = False

    inputs = layers.Input(
        shape=(
            IMAGE_SIZE,
            IMAGE_SIZE,
            3,
        )
    )

    x = layers.Lambda(
        preprocess_input
    )(inputs)

    x = base_model(
        x,
        training=False
    )

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(
        0.3
    )(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def save_class_names(
    class_names,
    output_path
):
    """Save class names to a JSON file."""

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            list(class_names),
            file,
            indent=4,
        )


def load_class_names(
    input_path
):
    """Load class names from a JSON file."""

    with open(
        input_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(
            file
        )


def save_model(
    model,
    model_path
):
    """Save trained model."""

    model_path = Path(
        model_path
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save(
        model_path
    )


def load_model(
    model_path
):
    """
    Load trained model.

    The saved model contains a Lambda layer
    using MobileNetV2 preprocess_input.
    We explicitly provide preprocess_input
    so Keras can deserialize the model correctly.
    """

    return tf.keras.models.load_model(
        model_path,
        custom_objects={
            "preprocess_input": preprocess_input
        }
    )
