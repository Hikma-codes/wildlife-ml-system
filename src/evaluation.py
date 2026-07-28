import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)



# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "wildlife_classifier.keras"
)

VALIDATION_DIR = (
    BASE_DIR
    / "data"
    / "raw"
    / "validation"
)

CLASS_NAMES_PATH = (
    BASE_DIR
    / "models"
    / "class_names.json"
)


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

print("Loading model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "preprocess_input":
        tf.keras.applications.mobilenet_v2.preprocess_input
    }
)

print("Model loaded successfully.")


# ---------------------------------------------------------
# LOAD CLASS NAMES
# ---------------------------------------------------------

with open(
    CLASS_NAMES_PATH,
    "r",
    encoding="utf-8"
) as file:

    class_names = json.load(file)


print(
    f"Loaded {len(class_names)} classes."
)


# ---------------------------------------------------------
# LOAD VALIDATION DATA
# IMPORTANT:
# DO NOT USE preprocess_input HERE.
# The model already performs preprocessing internally.
# ---------------------------------------------------------

validation_datagen = ImageDataGenerator()


validation_generator = (
    validation_datagen.flow_from_directory(
        VALIDATION_DIR,
        target_size=(224, 224),
        batch_size=32,
        class_mode="sparse",
        shuffle=False,
    )
)


print(
    f"Validation images: "
    f"{validation_generator.samples}"
)


# ---------------------------------------------------------
# VERIFY CLASS MAPPING
# ---------------------------------------------------------

print(
    "\nCLASS MAPPING USED BY VALIDATION GENERATOR:"
)

print(
    validation_generator.class_indices
)


print(
    "\nCLASS NAMES USED BY MODEL:"
)

for index, class_name in enumerate(
    class_names
):

    print(
        f"{index}: {class_name}"
    )


# ---------------------------------------------------------
# DIRECT MODEL EVALUATION
# ---------------------------------------------------------

print(
    "\n" + "=" * 60
)

print(
    "DIRECT MODEL EVALUATION"
)

print(
    "=" * 60
)


evaluation_results = model.evaluate(
    validation_generator,
    verbose=1
)


loss = evaluation_results[0]

accuracy = evaluation_results[1]


print(
    "\nDirect Keras Evaluation:"
)

print(
    f"Loss: {loss:.4f}"
)

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# ---------------------------------------------------------
# MAKE PREDICTIONS
# ---------------------------------------------------------

print(
    "\nMaking predictions..."
)


predictions = model.predict(
    validation_generator,
    verbose=1
)


predicted_classes = np.argmax(
    predictions,
    axis=1
)


true_classes = (
    validation_generator.classes
)


# ---------------------------------------------------------
# VERIFY PREDICTION COUNTS
# ---------------------------------------------------------

print(
    "\nPrediction count:"
)

print(
    len(predicted_classes)
)


print(
    "True label count:"
)

print(
    len(true_classes)
)


# ---------------------------------------------------------
# MANUAL ACCURACY
# ---------------------------------------------------------

manual_accuracy = np.mean(
    predicted_classes == true_classes
)


print(
    "\n" + "=" * 60
)

print(
    "MANUAL ACCURACY"
)

print(
    "=" * 60
)

print(
    f"{manual_accuracy * 100:.2f}%"
)


# ---------------------------------------------------------
# ACCURACY COMPARISON
# ---------------------------------------------------------

print(
    "\nACCURACY COMPARISON"
)

print(
    f"Keras model.evaluate(): "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Manual np.argmax accuracy: "
    f"{manual_accuracy * 100:.2f}%"
)


# ---------------------------------------------------------
# CLASSIFICATION REPORT
# ---------------------------------------------------------

print(
    "\n" + "=" * 60
)

print(
    "CLASSIFICATION REPORT"
)

print(
    "=" * 60
)


print(
    classification_report(
        true_classes,
        predicted_classes,
        target_names=class_names,
        zero_division=0,
    )
)


# ---------------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------------

print(
    "=" * 60
)

print(
    "CONFUSION MATRIX"
)

print(
    "=" * 60
)


cm = confusion_matrix(
    true_classes,
    predicted_classes,
)


print(
    "\nRows = Actual Class"
)

print(
    "Columns = Predicted Class\n"
)


print(
    "     "
    + " ".join(
        f"{i:4}"
        for i in range(
            len(class_names)
        )
    )
)


for i, row in enumerate(cm):

    print(
        f"{i:2} "
        + " ".join(
            f"{value:4}"
            for value in row
        )
    )


# ---------------------------------------------------------
# CLASS INDEX MAPPING
# ---------------------------------------------------------

print(
    "\n" + "=" * 60
)

print(
    "CLASS INDEX MAPPING"
)

print(
    "=" * 60
)


for index, class_name in enumerate(
    class_names
):

    print(
        f"{index}: {class_name}"
    )
