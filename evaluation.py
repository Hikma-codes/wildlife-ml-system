import pandas as pd
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ============================================================
# PATHS
# ============================================================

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

RESULTS_DIR = (
    BASE_DIR
    / "results"
)

VISUALIZATIONS_DIR = (
    BASE_DIR
    / "visualizations"
)


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

RESULTS_DIR.mkdir(
    exist_ok=True
)

VISUALIZATIONS_DIR.mkdir(
    exist_ok=True
)


print("=" * 70)
print("WILDLIFE AI MODEL EVALUATION")
print("=" * 70)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "preprocess_input": preprocess_input
    }
)

print("Model loaded successfully.")


# ============================================================
# LOAD CLASS NAMES
# ============================================================

with open(
    CLASS_NAMES_PATH,
    "r",
    encoding="utf-8"
) as file:

    class_names = json.load(file)


print(
    f"Loaded {len(class_names)} classes."
)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print("\nLoading validation dataset...")

validation_datagen = ImageDataGenerator()


validation_generator = validation_datagen.flow_from_directory(
    VALIDATION_DIR,
    target_size=(224, 224),
    batch_size=32,
    class_mode="sparse",
    shuffle=False,
)


print(
    f"Validation images: "
    f"{validation_generator.samples}"
)


# ============================================================
# CHECK CLASS MAPPING
# ============================================================

print("\nChecking class mapping...")

expected_mapping = {
    class_name: index
    for index, class_name in enumerate(class_names)
}


if validation_generator.class_indices != expected_mapping:

    print(
        "\nWARNING: CLASS MAPPING MISMATCH DETECTED!"
    )

    print(
        "Generator mapping:",
        validation_generator.class_indices
    )

    print(
        "Expected mapping:",
        expected_mapping
    )

else:

    print(
        "Class mapping verified successfully."
    )


# ============================================================
# DIRECT MODEL EVALUATION
# ============================================================

print("\n" + "=" * 70)

print("DIRECT MODEL EVALUATION")

print("=" * 70)


loss, accuracy = model.evaluate(
    validation_generator,
    verbose=1
)


print("\nDirect Keras Evaluation:")

print(
    f"Loss: {loss:.4f}"
)

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# RESET GENERATOR
# ============================================================

validation_generator.reset()


# ============================================================
# MAKE PREDICTIONS
# ============================================================

print("\nMaking predictions...")

predictions = model.predict(
    validation_generator,
    verbose=1
)


# ============================================================
# GET PREDICTED CLASSES
# ============================================================

predicted_classes = np.argmax(
    predictions,
    axis=1
)


# ============================================================
# GET TRUE CLASSES
# ============================================================

true_classes = validation_generator.classes


# ============================================================
# MANUAL ACCURACY
# ============================================================

manual_accuracy = np.mean(
    predicted_classes == true_classes
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)

print("CLASSIFICATION REPORT")

print("=" * 70)


report = classification_report(
    true_classes,
    predicted_classes,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0,
)


print(report)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_dict = classification_report(
    true_classes,
    predicted_classes,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0,
    output_dict=True,
)


report_json_path = (
    RESULTS_DIR
    / "classification_report.json"
)


with open(
    report_json_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report_dict,
        file,
        indent=4
    )


# ============================================================
# SAVE CLASSIFICATION REPORT AS CSV
# ============================================================


report_dataframe = pd.DataFrame(
    report_dict
).transpose()


report_csv_path = (
    RESULTS_DIR
    / "classification_report.csv"
)


report_dataframe.to_csv(
    report_csv_path
)


print(
    f"\nClassification report saved to:"
)

print(
    report_csv_path
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 70)

print("CONFUSION MATRIX")

print("=" * 70)


cm = confusion_matrix(
    true_classes,
    predicted_classes,
    labels=list(range(len(class_names)))
)


print(
    "\nRows = Actual Class"
)

print(
    "Columns = Predicted Class"
)


print(
    cm
)


# ============================================================
# SAVE CONFUSION MATRIX AS CSV
# ============================================================

cm_dataframe = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names,
)


cm_csv_path = (
    RESULTS_DIR
    / "confusion_matrix.csv"
)


cm_dataframe.to_csv(
    cm_csv_path
)


print(
    f"\nConfusion matrix saved to:"
)

print(
    cm_csv_path
)


# ============================================================
# CREATE PROFESSIONAL CONFUSION MATRIX VISUALIZATION
# ============================================================

print("\nGenerating confusion matrix visualization...")


plt.figure(
    figsize=(14, 12)
)


plt.imshow(
    cm,
    interpolation="nearest"
)


plt.title(
    "Wildlife AI Classifier - Confusion Matrix",
    fontsize=16,
    fontweight="bold",
    pad=20,
)


plt.colorbar()


tick_marks = np.arange(
    len(class_names)
)


plt.xticks(
    tick_marks,
    class_names,
    rotation=45,
    ha="right"
)


plt.yticks(
    tick_marks,
    class_names
)


threshold = cm.max() / 2


for i in range(
    cm.shape[0]
):

    for j in range(
        cm.shape[1]
    ):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            horizontalalignment="center",
            verticalalignment="center",
            fontsize=9,
            fontweight="bold",
        )


plt.ylabel(
    "Actual Class",
    fontsize=12,
    fontweight="bold"
)


plt.xlabel(
    "Predicted Class",
    fontsize=12,
    fontweight="bold"
)


plt.tight_layout()


confusion_matrix_path = (
    VISUALIZATIONS_DIR
    / "confusion_matrix.png"
)


plt.savefig(
    confusion_matrix_path,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print(
    f"Confusion matrix visualization saved to:"
)

print(
    confusion_matrix_path
)


# ============================================================
# SAVE EVALUATION SUMMARY
# ============================================================

macro_precision = report_dict[
    "macro avg"
]["precision"]


macro_recall = report_dict[
    "macro avg"
]["recall"]


macro_f1 = report_dict[
    "macro avg"
]["f1-score"]


weighted_precision = report_dict[
    "weighted avg"
]["precision"]


weighted_recall = report_dict[
    "weighted avg"
]["recall"]


weighted_f1 = report_dict[
    "weighted avg"
]["f1-score"]


evaluation_summary = {

    "project": "Wildlife AI Classifier",

    "model": "MobileNetV2",

    "method": "Transfer Learning",

    "input_size": "224x224",

    "number_of_classes": len(
        class_names
    ),

    "validation_images": int(
        validation_generator.samples
    ),

    "validation_accuracy": round(
        float(accuracy),
        4
    ),

    "validation_accuracy_percent": round(
        float(accuracy * 100),
        2
    ),

    "manual_accuracy_percent": round(
        float(manual_accuracy * 100),
        2
    ),

    "loss": round(
        float(loss),
        4
    ),

    "macro_precision": round(
        float(macro_precision),
        4
    ),

    "macro_recall": round(
        float(macro_recall),
        4
    ),

    "macro_f1_score": round(
        float(macro_f1),
        4
    ),

    "weighted_precision": round(
        float(weighted_precision),
        4
    ),

    "weighted_recall": round(
        float(weighted_recall),
        4
    ),

    "weighted_f1_score": round(
        float(weighted_f1),
        4
    ),

    "classes": class_names,

}


summary_path = (
    RESULTS_DIR
    / "evaluation_summary.json"
)


with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        evaluation_summary,
        file,
        indent=4
    )


print(
    f"\nEvaluation summary saved to:"
)

print(
    summary_path
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("FINAL EVALUATION SUMMARY")

print("=" * 70)


print(
    f"Validation Images: "
    f"{validation_generator.samples}"
)


print(
    f"Number of Classes: "
    f"{len(class_names)}"
)


print(
    f"Validation Accuracy: "
    f"{accuracy * 100:.2f}%"
)


print(
    f"Manual Accuracy: "
    f"{manual_accuracy * 100:.2f}%"
)


print(
    f"Macro F1-Score: "
    f"{macro_f1:.4f}"
)


print(
    f"Weighted F1-Score: "
    f"{weighted_f1:.4f}"
)


print(
    f"Loss: "
    f"{loss:.4f}"
)


print("\nGenerated Evaluation Files:")

print(
    f"✓ {report_json_path}"
)

print(
    f"✓ {report_csv_path}"
)

print(
    f"✓ {cm_csv_path}"
)

print(
    f"✓ {confusion_matrix_path}"
)

print(
    f"✓ {summary_path}"
)


print("\n" + "=" * 70)

print(
    "EVALUATION COMPLETED SUCCESSFULLY"
)

print("=" * 70)
