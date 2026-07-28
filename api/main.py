from pathlib import Path
import shutil
import uuid

from fastapi import (
    FastAPI,
    File,
    UploadFile,
    HTTPException,
)

from src.config import (
    APP_NAME,
    APP_VERSION,
    UPLOADED_DATA_DIR,
)

from src.database import (
    init_db,
    save_prediction,
)

from src.prediction import (
    WildlifePredictor,
)


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
)


init_db()

predictor = WildlifePredictor()


@app.get("/")
def root():
    return {
        "message": "Wildlife ML System API",
        "status": "running",
        "version": APP_VERSION,
    }


@app.get("/health")
def health():
    model_loaded = (
        predictor.model is not None
    )

    return {
        "status": "healthy",
        "model_loaded": model_loaded,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):
    allowed_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
    }

    extension = Path(
        file.filename
    ).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported file type. "
                "Please upload an image."
            ),
        )

    unique_filename = (
        f"{uuid.uuid4()}{extension}"
    )

    file_path = (
        UPLOADED_DATA_DIR /
        unique_filename
    )

    with open(
        file_path,
        "wb",
    ) as buffer:
        shutil.copyfileobj(
            file.file,
            buffer,
        )

    try:
        result = predictor.predict(
            file_path
        )

        save_prediction(
            filename=file.filename,
            predicted_class=(
                result["predicted_class"]
            ),
            confidence=(
                result["confidence"]
            ),
        )

        return {
            "filename": file.filename,
            **result,
        }

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )
