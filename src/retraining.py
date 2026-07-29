from pathlib import Path
import shutil

from src.config import (
    RETRAINING_DATA_DIR,
    TRAIN_DIR,
)
from src.database import (
    SessionLocal,
    RetrainingData,
)


ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def add_uploaded_data_to_training():
    """
    Process labelled images uploaded for model retraining.

    Expected directory structure:

    data/uploaded/retraining/
        AnimalClass/
            image1.jpg
            image2.jpg

    Each uploaded image is:
    1. Validated by checking its file extension.
    2. Recorded in the database.
    3. Copied into the corresponding training class directory.

    The class directory name is used as the image label.
    """

    if not RETRAINING_DATA_DIR.exists():
        print("No retraining data directory found.")
        return 0

    uploaded_files = 0

    db = SessionLocal()

    try:

        # -----------------------------------------------------
        # LOOP THROUGH UPLOADED CLASS DIRECTORIES
        # -----------------------------------------------------

        for class_dir in RETRAINING_DATA_DIR.iterdir():

            if not class_dir.is_dir():
                continue

            class_name = class_dir.name

            # -------------------------------------------------
            # CREATE TARGET TRAINING DIRECTORY
            # -------------------------------------------------

            target_class_dir = (
                TRAIN_DIR / class_name
            )

            target_class_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # -------------------------------------------------
            # PROCESS EACH UPLOADED IMAGE
            # -------------------------------------------------

            for image_file in class_dir.iterdir():

                if not image_file.is_file():
                    continue

                # ---------------------------------------------
                # VALIDATE FILE TYPE
                # ---------------------------------------------

                if (
                    image_file.suffix.lower()
                    not in ALLOWED_EXTENSIONS
                ):
                    print(
                        f"Skipping unsupported file: "
                        f"{image_file.name}"
                    )
                    continue

                # ---------------------------------------------
                # SAVE RETRAINING DATA RECORD
                # ---------------------------------------------

                record = RetrainingData(
                    filename=image_file.name,
                    class_name=class_name,
                    source_path=str(image_file),
                )

                db.add(record)

                # ---------------------------------------------
                # COPY IMAGE INTO TRAINING DATASET
                # ---------------------------------------------

                target_path = (
                    target_class_dir
                    / image_file.name
                )

                shutil.copy2(
                    image_file,
                    target_path
                )

                uploaded_files += 1

                print(
                    f"Added {image_file.name} "
                    f"to training class "
                    f"{class_name}"
                )

        # -----------------------------------------------------
        # SAVE ALL DATABASE RECORDS
        # -----------------------------------------------------

        db.commit()

        print(
            f"Successfully added "
            f"{uploaded_files} uploaded images "
            f"to the training dataset."
        )

        return uploaded_files

    except Exception:

        db.rollback()

        raise

    finally:

        db.close()
