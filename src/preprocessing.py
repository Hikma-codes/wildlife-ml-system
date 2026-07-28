from pathlib import Path

import numpy as np
from PIL import Image

from src.config import IMAGE_SIZE


ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def is_valid_image(file_path):
    """Check whether a file has a supported image extension."""
    return Path(file_path).suffix.lower() in ALLOWED_EXTENSIONS


def load_and_preprocess_image(image_path):
    """
    Load an image and resize it to the required dimensions.

    The trained model already applies MobileNetV2's
    preprocess_input internally, so preprocessing must
    NOT be applied here.
    """

    image = Image.open(
        image_path
    ).convert("RGB")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


def preprocess_image_array(image):
    """
    Prepare a PIL Image or NumPy array for the model.

    The trained model already applies MobileNetV2's
    preprocess_input internally.
    """

    if isinstance(
        image,
        Image.Image
    ):

        image = image.convert(
            "RGB"
        )

        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        image = np.array(
            image,
            dtype=np.float32
        )

    else:

        image = np.asarray(
            image
        )

        if image.ndim == 2:

            image = np.stack(
                [image] * 3,
                axis=-1
            )

        image = Image.fromarray(
            image.astype("uint8")
        )

        image = image.convert(
            "RGB"
        )

        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        image = np.array(
            image,
            dtype=np.float32
        )

    image = np.expand_dims(
        image,
        axis=0
    )

    return image
