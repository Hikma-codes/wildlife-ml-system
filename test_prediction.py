import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "wildlife_classifier.keras"
)

CLASS_NAMES_PATH = (
    BASE_DIR
    / "models"
    / "class_names.json"
)

TEST_DIR = (
    BASE_DIR
    / "data"
    / "test_images"
)


print("Loading model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "preprocess_input": preprocess_input
    }
)

print("Model loaded successfully.")


with open(
    CLASS_NAMES_PATH,
    "r",
    encoding="utf-8"
) as file:

    class_names = json.load(file)


print(
    f"Loaded {len(class_names)} classes."
)

print("\n=== WILDLIFE PREDICTION TEST ===\n")


for image_path in sorted(
    TEST_DIR.iterdir()
):

    if not image_path.is_file():
        continue

    try:

        image = Image.open(
            image_path
        ).convert(
            "RGB"
        )

        image = image.resize(
            (224, 224)
        )

        image_array = np.array(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        top_indices = np.argsort(
            predictions
        )[-3:][::-1]

        print(
            f"Image: {image_path.name}"
        )

        for rank, index in enumerate(
            top_indices,
            start=1
        ):

            print(
                f"  {rank}. "
                f"{class_names[index]} "
                f"({predictions[index] * 100:.2f}%)"
            )

        print(
            "-" * 50
        )

    except Exception as e:

        print(
            f"Error processing "
            f"{image_path.name}: {e}"
        )
