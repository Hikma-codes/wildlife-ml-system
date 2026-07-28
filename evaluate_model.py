from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from src.prediction import WildlifePredictor


# ============================================================
# PATHS
# ============================================================

VALIDATION_DIR = Path(
    "data/raw/validation"
)


# ============================================================
# IMAGE EXTENSIONS
# ============================================================

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# LOAD PREDICTOR
# ============================================================

print("Loading WildlifePredictor...")

predictor = WildlifePredictor()

print("WildlifePredictor loaded successfully.")


# ============================================================
# COLLECT VALIDATION IMAGES
# ============================================================

images = []

for class_folder in sorted(
    VALIDATION_DIR.iterdir()
):

    if not class_folder.is_dir():
        continue

    actual_class = class_folder.name

    for image_path in sorted(
        class_folder.iterdir()
    ):

        if (
            image_path.is_file()
            and image_path.suffix.lower()
            in ALLOWED_EXTENSIONS
        ):

            images.append(
                (
                    image_path,
                    actual_class
                )
            )


print(
    f"\nTotal validation images found: "
    f"{len(images)}"
)


# ============================================================
# RUN PREDICTIONS
# ============================================================

y_true = []
y_pred = []


print(
    "\nRunning predictions..."
)


for index, (
    image_path,
    actual_class
) in enumerate(
    images,
    start=1
):

    result = predictor.predict(
        str(image_path)
    )

    predicted_class = result[
        "predicted_class"
    ]

    y_true.append(
        actual_class
    )

    y_pred.append(
        predicted_class
    )

    if (
        index % 25
        == 0
    ):

        print(
            f"Processed "
            f"{index}/"
            f"{len(images)}"
        )


# ============================================================
# GET CLASS NAMES
# ============================================================

class_names = sorted(
    set(y_true)
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print(
    "\n"
    + "=" * 70
)

print(
    "CLASSIFICATION REPORT"
)

print(
    "=" * 70
)


report = classification_report(
    y_true,
    y_pred,
    labels=class_names,
    target_names=class_names,
    zero_division=0,
)


print(
    report
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print(
    "=" * 70
)

print(
    "CONFUSION MATRIX"
)

print(
    "=" * 70
)


cm = confusion_matrix(
    y_true,
    y_pred,
    labels=class_names,
)


print(
    cm
)


# ============================================================
# CREATE CONFUSION MATRIX VISUALIZATION
# ============================================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names,
)


fig, ax = plt.subplots(
    figsize=(14, 14)
)


disp.plot(
    ax=ax,
    xticks_rotation=45,
)


plt.title(
    "Wildlife Classification Confusion Matrix"
)


plt.tight_layout()


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

output_path = Path(
    "confusion_matrix.png"
)


plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight",
)


print(
    f"\nConfusion matrix saved to: "
    f"{output_path}"
)


plt.show()
