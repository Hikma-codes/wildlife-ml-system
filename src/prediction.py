from pathlib import Path

import numpy as np

from src.config import (
    CLASS_NAMES_PATH,
    CONFIDENCE_THRESHOLD,
    MODEL_PATH,
)

from src.model import (
    load_model,
    load_class_names,
)

from src.preprocessing import (
    load_and_preprocess_image,
)


class WildlifePredictor:

    def __init__(
        self,
        model_path=MODEL_PATH,
        class_names_path=CLASS_NAMES_PATH,
    ):

        self.model_path = Path(
            model_path
        )

        self.class_names_path = Path(
            class_names_path
        )

        self.model = None

        self.class_names = []

        self.load()


    def load(self):
        """
        Load the trained model
        and class names.
        """

        if self.model_path.exists():

            self.model = load_model(
                self.model_path
            )

        if self.class_names_path.exists():

            self.class_names = load_class_names(
                self.class_names_path
            )


    def predict(
        self,
        image_path,
    ):
        """
        Predict the wildlife class
        for an image.

        Returns the main prediction,
        confidence score, prediction status,
        and top 3 predictions.
        """

        # ========================================================
        # VERIFY MODEL
        # ========================================================

        if self.model is None:

            raise FileNotFoundError(
                "Trained model not found. "
                "Please train the model first."
            )


        # ========================================================
        # VERIFY CLASS NAMES
        # ========================================================

        if not self.class_names:

            raise FileNotFoundError(
                "Class names not found. "
                "Please train the model first."
            )


        # ========================================================
        # PREPROCESS IMAGE
        # ========================================================

        processed_image = (
            load_and_preprocess_image(
                image_path
            )
        )


        # ========================================================
        # MAKE PREDICTION
        # ========================================================

        predictions = self.model.predict(
            processed_image,
            verbose=0,
        )


        probabilities = predictions[0]


        # ========================================================
        # GET TOP 3 PREDICTIONS
        # ========================================================

        top_3_indices = np.argsort(
            probabilities
        )[-3:][::-1]


        top_predictions = []


        for index in top_3_indices:

            confidence = float(
                probabilities[index]
            )

            top_predictions.append(
                {
                    "class": self.class_names[
                        int(index)
                    ],

                    "confidence": round(
                        confidence * 100,
                        2,
                    ),
                }
            )


        # ========================================================
        # MAIN PREDICTION
        # ========================================================

        predicted_index = int(
            top_3_indices[0]
        )


        predicted_class = (
            self.class_names[
                predicted_index
            ]
        )


        confidence = float(
            probabilities[
                predicted_index
            ]
        )


        # ========================================================
        # DETERMINE CONFIDENCE STATUS
        # ========================================================

        if (
            confidence
            < CONFIDENCE_THRESHOLD
        ):

            status = (
                "low_confidence"
            )

        else:

            status = (
                "confident"
            )


        # ========================================================
        # RETURN PREDICTION RESULT
        # ========================================================

        return {

            "predicted_class":
                predicted_class,

            "confidence":
                round(
                    confidence * 100,
                    2,
                ),

            "confidence_percentage":
                round(
                    confidence * 100,
                    2,
                ),

            "status":
                status,

            "top_predictions":
                top_predictions,

        }