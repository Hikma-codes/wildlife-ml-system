from src.retraining import add_uploaded_data_to_training
from src.config import RAW_DATA_DIR
from src.training import train_model


def main():

    print("Adding uploaded data...")
    add_uploaded_data_to_training()

    print("Starting model retraining...")

    train_dir = RAW_DATA_DIR / "train"
    validation_dir = RAW_DATA_DIR / "validation"

    train_model(
        train_dir=train_dir,
        validation_dir=validation_dir
    )

    print("Retraining completed successfully.")


if __name__ == "__main__":
    main()
