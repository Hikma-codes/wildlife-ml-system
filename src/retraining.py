from pathlib import Path
import shutil

from src.config import (
    RETRAINING_DATA_DIR,
    RAW_DATA_DIR,
)


def add_uploaded_data_to_training():
    """
    Copy uploaded retraining images into the training dataset.

    Expected structure:

    data/uploaded/retraining/
        Lion/
            new_lion.jpg
        Elephant/
            new_elephant.jpg

    Images are copied into:

    data/raw/train/
        Lion/
        Elephant/
    """

    train_dir = RAW_DATA_DIR / "train"

    if not RETRAINING_DATA_DIR.exists():
        print("No uploaded retraining data found.")
        return 0

    train_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    copied_count = 0

    for class_dir in RETRAINING_DATA_DIR.iterdir():

        if not class_dir.is_dir():
            continue

        destination_dir = (
            train_dir / class_dir.name
        )

        destination_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for image_file in class_dir.iterdir():

            if not image_file.is_file():
                continue

            destination = (
                destination_dir / image_file.name
            )

            shutil.copy2(
                image_file,
                destination
            )

            copied_count += 1

    print(
        f"Copied {copied_count} images "
        "into the training dataset."
    )

    return copied_count
