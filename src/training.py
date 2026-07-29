from pathlib import Path

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.config import (
    IMAGE_SIZE,
    MODELS_DIR,
    EPOCHS,
    BATCH_SIZE,
)

from src.model import (
    create_model,
    save_class_names,
    save_model,
)


def train_model(
    train_dir,
    validation_dir,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
):
    """
    Train a fresh wildlife classification model.

    Image preprocessing is handled inside the model
    using MobileNetV2 preprocess_input.
    """

    train_dir = Path(train_dir)
    validation_dir = Path(validation_dir)

    model_path = (
        MODELS_DIR /
        "wildlife_classifier.keras"
    )

    class_names_path = (
        MODELS_DIR /
        "class_names.json"
    )

    print("Starting data preprocessing...")

    # ---------------------------------------------------------
    # TRAINING DATA AUGMENTATION
    # ---------------------------------------------------------

    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
    )

    # ---------------------------------------------------------
    # VALIDATION DATA
    # ---------------------------------------------------------

    validation_datagen = ImageDataGenerator()

    # ---------------------------------------------------------
    # LOAD TRAINING DATA
    # ---------------------------------------------------------

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(
            IMAGE_SIZE,
            IMAGE_SIZE,
        ),
        batch_size=batch_size,
        class_mode="sparse",
        shuffle=True,
    )

    # ---------------------------------------------------------
    # LOAD VALIDATION DATA
    # ---------------------------------------------------------

    validation_generator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=(
            IMAGE_SIZE,
            IMAGE_SIZE,
        ),
        batch_size=batch_size,
        class_mode="sparse",
        shuffle=False,
    )

    # ---------------------------------------------------------
    # DETERMINE NUMBER OF CLASSES
    # ---------------------------------------------------------

    num_classes = len(
        train_generator.class_indices
    )

    print(
        f"Found {num_classes} wildlife classes."
    )

    print(
        f"Training images: "
        f"{train_generator.samples}"
    )

    print(
        f"Validation images: "
        f"{validation_generator.samples}"
    )

    # ---------------------------------------------------------
    # CREATE FRESH MODEL
    # ---------------------------------------------------------

    print(
        "Creating fresh MobileNetV2 "
        "transfer-learning model..."
    )

    model = create_model(
        num_classes=num_classes
    )

    # ---------------------------------------------------------
    # TRAIN MODEL
    # ---------------------------------------------------------

    print(
        "Starting model training..."
    )

    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=epochs,
    )

    # ---------------------------------------------------------
    # CREATE CLASS NAME LIST
    # ---------------------------------------------------------

    class_names = [
        None
    ] * num_classes

    for class_name, index in (
        train_generator.class_indices.items()
    ):

        class_names[index] = class_name

    # ---------------------------------------------------------
    # SAVE MODEL
    # ---------------------------------------------------------

    print(
        f"Saving model to: "
        f"{model_path}"
    )

    save_model(
        model,
        model_path,
    )

    # ---------------------------------------------------------
    # SAVE CLASS NAMES
    # ---------------------------------------------------------

    save_class_names(
        class_names,
        class_names_path,
    )

    print(
        "Model and class names "
        "saved successfully."
    )

    return (
        model,
        history,
        class_names,
    )
