from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

import tensorflow as tf
import numpy as np
from PIL import Image
import io
import json
from pathlib import Path


# ============================================================
# CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Wildlife Classification API",
    description="API for classifying wildlife images using MobileNetV2",
    version="1.0.0"
)


# ============================================================
# ENABLE CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# DEFINE FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "wildlife_classifier.keras"
)

CLASS_NAMES_PATH = (
    BASE_DIR
    / "models"
    / "class_names.json"
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("Loading wildlife classification model...")

try:

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "preprocess_input": preprocess_input
        }
    )

    print("Model loaded successfully.")

except Exception as e:

    print(
        f"Error loading model: {str(e)}"
    )

    model = None


# ============================================================
# LOAD CLASS NAMES
# ============================================================

try:

    with open(
        CLASS_NAMES_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        class_names = json.load(file)

    print(
        f"Loaded {len(class_names)} animal classes."
    )

except Exception as e:

    print(
        f"Error loading class names: {str(e)}"
    )

    class_names = []


# ============================================================
# MODEL SETTINGS
# ============================================================

IMG_SIZE = (
    224,
    224
)


# ============================================================
# HOME ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Wildlife Classification API is running",
        "model": "MobileNetV2",
        "number_of_classes": len(class_names),
        "classes": class_names
    }


# ============================================================
# HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
def health():

    model_loaded = (
        model is not None
    )

    classes_loaded = (
        len(class_names) > 0
    )

    if model_loaded and classes_loaded:

        return {
            "status": "healthy",
            "model_loaded": True,
            "classes_loaded": True,
            "number_of_classes": len(class_names)
        }

    return {
        "status": "unhealthy",
        "model_loaded": model_loaded,
        "classes_loaded": classes_loaded,
        "number_of_classes": len(class_names)
    }


# ============================================================
# MODEL INFORMATION ENDPOINT
# ============================================================

@app.get("/model-info")
def model_info():

    return {
        "model": "MobileNetV2",
        "method": "Transfer Learning",
        "input_size": "224x224",
        "number_of_classes": len(class_names),
        "classes": class_names
    }


# ============================================================
# PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    # --------------------------------------------------------
    # CHECK MODEL
    # --------------------------------------------------------

    if model is None:

        raise HTTPException(
            status_code=503,
            detail=(
                "Model is not available. "
                "Please check the trained model file."
            )
        )

    # --------------------------------------------------------
    # CHECK CLASS NAMES
    # --------------------------------------------------------

    if not class_names:

        raise HTTPException(
            status_code=503,
            detail=(
                "Class names are not available. "
                "Please check the class names file."
            )
        )

    # --------------------------------------------------------
    # CHECK FILE TYPE
    # --------------------------------------------------------

    if not file.content_type:

        raise HTTPException(
            status_code=400,
            detail=(
                "File type could not be determined."
            )
        )

    if not file.content_type.startswith(
        "image/"
    ):

        raise HTTPException(
            status_code=400,
            detail=(
                "Please upload a valid image file."
            )
        )

    try:

        # ----------------------------------------------------
        # READ IMAGE
        # ----------------------------------------------------

        image_data = await file.read()

        # ----------------------------------------------------
        # CHECK EMPTY FILE
        # ----------------------------------------------------

        if not image_data:

            raise HTTPException(
                status_code=400,
                detail=(
                    "The uploaded image is empty."
                )
            )

        # ----------------------------------------------------
        # OPEN IMAGE
        # ----------------------------------------------------

        image = Image.open(
            io.BytesIO(
                image_data
            )
        ).convert(
            "RGB"
        )

        # ----------------------------------------------------
        # RESIZE IMAGE
        # ----------------------------------------------------

        image = image.resize(
            IMG_SIZE
        )

        # ----------------------------------------------------
        # CONVERT IMAGE TO NUMPY ARRAY
        # ----------------------------------------------------

        image_array = np.array(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # ----------------------------------------------------
        # MAKE PREDICTION
        # ----------------------------------------------------

        predictions = model.predict(
            image_array,
            verbose=0
        )

        probabilities = predictions[0]

        # ----------------------------------------------------
        # GET TOP 3 PREDICTIONS
        # ----------------------------------------------------

        top_3_indices = np.argsort(
            probabilities
        )[-3:][::-1]

        top_predictions = []

        for index in top_3_indices:

            top_predictions.append(
                {
                    "class": class_names[
                        int(index)
                    ],

                    "confidence": round(
                        float(
                            probabilities[index]
                        ) * 100,
                        2
                    )
                }
            )

        # ----------------------------------------------------
        # MAIN PREDICTION
        # ----------------------------------------------------

        predicted_index = int(
            top_3_indices[0]
        )

        predicted_class = class_names[
            predicted_index
        ]

        confidence = float(
            probabilities[
                predicted_index
            ]
        )

        # ----------------------------------------------------
        # RETURN RESULTS
        # ----------------------------------------------------

        return {

            "filename": file.filename,

            "predicted_class":
                predicted_class,

            "confidence":
                round(
                    confidence * 100,
                    2
                ),

            "top_predictions":
                top_predictions

        }

    except HTTPException:

        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=(
                f"Prediction failed: {str(e)}"
            )
        )
