from src.config import RAW_DATA_DIR
from src.training import train_model


if __name__ == "__main__":

    train_dir = (
        RAW_DATA_DIR / "train"
    )

    validation_dir = (
        RAW_DATA_DIR / "validation"
    )

    print(
        "Starting wildlife model training..."
    )

    model, history, class_names = train_model(
        train_dir=train_dir,
        validation_dir=validation_dir,
        epochs=10,
        batch_size=32,
    )

    print(
        "Training completed successfully."
    )

    print(
        "Classes:",
        class_names,
    )
