from pathlib import Path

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
# COLLECT ALL VALIDATION IMAGES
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

correct = 0
incorrect = 0

low_confidence_count = 0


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

    confidence = result[
        "confidence_percentage"
    ]

    status = result[
        "status"
    ]

    if (
        predicted_class
        == actual_class
    ):

        correct += 1

    else:

        incorrect += 1

        print(
            f"\nINCORRECT:"
        )

        print(
            f"Image: {image_path}"
        )

        print(
            f"Actual: {actual_class}"
        )

        print(
            f"Predicted: "
            f"{predicted_class}"
        )

        print(
            f"Confidence: "
            f"{confidence}%"
        )

    if (
        status
        == "low_confidence"
    ):

        low_confidence_count += 1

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
# FINAL RESULTS
# ============================================================

total = len(images)


accuracy = (
    correct / total
    if total > 0
    else 0
)


print(
    "\n"
    + "=" * 60
)

print(
    "FINAL PREDICTION PIPELINE TEST"
)

print(
    "=" * 60
)


print(
    f"Total images: "
    f"{total}"
)


print(
    f"Correct predictions: "
    f"{correct}"
)


print(
    f"Incorrect predictions: "
    f"{incorrect}"
)


print(
    f"Accuracy: "
    f"{accuracy * 100:.2f}%"
)


print(
    f"Low-confidence predictions: "
    f"{low_confidence_count}"
)


print(
    "=" * 60
)
