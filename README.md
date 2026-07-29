# Wildlife AI Classifier

A complete Machine Learning Operations (MLOps) project for classifying wildlife images using a **MobileNetV2 transfer-learning model**. The system provides an interactive **Streamlit web application** for image prediction and a **FastAPI backend** for serving model predictions.

The project also includes a retraining pipeline that allows new labelled wildlife images to be added to the training dataset and used to retrain the classification model.

## Project Links

- GitHub Repository:
  https://github.com/Hikma-codes/wildlife-ml-system

- Video Demonstration:
  https://youtu.be/eCwXeO5LG30


## 1. Project Overview

The **Wildlife AI Classifier** is an end-to-end machine learning application designed to classify wildlife images into one of 15 animal categories.

The system uses:

* **MobileNetV2** as a pre-trained convolutional neural network
* **Transfer learning** for wildlife image classification
* **TensorFlow/Keras** for model development and training
* **FastAPI** for the prediction API
* **Streamlit** for the user-facing web interface
* **SQLite/SQLAlchemy** for storing prediction records and retraining data
* **Pytest** for automated testing
* **Locust** configuration for load-testing support

The system supports two main workflows:

1. **Prediction** – A user uploads a wildlife image through the Streamlit interface and receives a predicted animal class and confidence score.
2. **Retraining** – New labelled wildlife images can be added to the retraining dataset, validated, saved, preprocessed, and incorporated into the training dataset before retraining the model.


# 2. Supported Wildlife Classes

The trained model recognizes the following 15 classes:

1. Bear
2. Bird
3. Cat
4. Cow
5. Deer
6. Dog
7. Dolphin
8. Elephant
9. Giraffe
10. Horse
11. Kangaroo
12. Lion
13. Panda
14. Tiger
15. Zebra


# 3. Model Information

The project uses **MobileNetV2**, a convolutional neural network pre-trained on ImageNet.

The model is used through **transfer learning**.

The original MobileNetV2 classification head is removed using:

```python
include_top=False
```

The pre-trained base model is initially frozen:

```python
base_model.trainable = False
```

A custom classification head is then added:

1. MobileNetV2 feature extraction
2. Global Average Pooling
3. Dropout regularization
4. Dense output layer
5. Softmax activation

The final Dense layer contains 15 output neurons, one for each wildlife class.

### Model architecture

```text
Input Image
    |
    v
Resize to 224 x 224
    |
    v
MobileNetV2 Preprocessing
    |
    v
Pre-trained MobileNetV2 Base
    |
    v
Global Average Pooling
    |
    v
Dropout (0.3)
    |
    v
Dense Layer (15 classes)
    |
    v
Softmax
    |
    v
Predicted Wildlife Class
```

The model uses:

* **Input size:** 224 × 224 × 3
* **Pre-trained model:** MobileNetV2
* **Transfer learning:** Yes
* **Optimizer:** Adam
* **Learning rate:** 0.0001
* **Loss function:** Sparse Categorical Crossentropy
* **Regularization:** Dropout (0.3)
* **Batch size:** 32
* **Epochs:** 20 configured by default
* **Number of classes:** 15



# 4. Dataset and Preprocessing

The model expects image data to be organized into separate directories according to their class labels.

The training data follows this structure:

```text
data/
└── raw/
    ├── train/
    │   ├── Bear/
    │   ├── Bird/
    │   ├── Cat/
    │   ├── Cow/
    │   ├── Deer/
    │   ├── Dog/
    │   ├── Dolphin/
    │   ├── Elephant/
    │   ├── Giraffe/
    │   ├── Horse/
    │   ├── Kangaroo/
    │   ├── Lion/
    │   ├── Panda/
    │   ├── Tiger/
    │   └── Zebra/
    │
    └── validation/
        ├── Bear/
        ├── Bird/
        ├── Cat/
        ├── Cow/
        ├── Deer/
        ├── Dog/
        ├── Dolphin/
        ├── Elephant/
        ├── Giraffe/
        ├── Horse/
        ├── Kangaroo/
        ├── Lion/
        ├── Panda/
        ├── Tiger/
        └── Zebra/
```

Images are resized to:

```text
224 × 224 pixels
```

Supported image formats include:

* `.jpg`
* `.jpeg`
* `.png`
* `.bmp`
* `.webp`

During training, data augmentation is applied to improve generalization.

The training pipeline uses:

* Rotation up to 20 degrees
* Width shifting up to 20%
* Height shifting up to 20%
* Horizontal flipping
* Zooming up to 20%

Validation images are not augmented.

MobileNetV2's `preprocess_input` function is applied inside the model itself. This ensures that images submitted for prediction follow the same preprocessing logic used by the trained model.



# 5. Project Structure

The main project structure is:

```text
wildlife_ml_system/
│
├── backend/
│   └── main.py
│
├── data/
│   ├── raw/
│   │   ├── train/
│   │   └── validation/
│   ├── uploaded/
│   │   └── retraining/
│   └── processed/
│
├── models/
│   ├── wildlife_classifier.keras
│   └── class_names.json
│
├── notebooks/
│   └── Wildlife_ML_System.ipynb
│
├── results/
│   ├── evaluation_summary.json
│   ├── classification_report.csv
│   └── confusion_matrix.csv
│
├── scripts/
│   ├── download_data.py
│   └── retrain_model.py
│
├── src/
│   ├── config.py
│   ├── database.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── retraining.py
│   └── training.py
│
├── tests/
│   ├── test_api.py
│   ├── test_prediction.py
│   └── test_preprocessing.py
│
├── visualizations/
│
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

### Important directories

**`backend/`**

Contains the FastAPI application responsible for serving model predictions.

**`src/`**

Contains the main machine learning and application logic, including model creation, training, preprocessing, database operations, and retraining.

**`models/`**

Contains the trained model and the class-name mapping.

**`data/raw/`**

Contains the training and validation datasets.

**`data/uploaded/retraining/`**

Contains new labelled images that are added for model retraining.

**`results/`**

Contains model evaluation outputs, including accuracy, precision, recall, F1-score, and the confusion matrix.

**`notebooks/`**

Contains the Jupyter Notebook used for model development, preprocessing, training, and evaluation.

**`tests/`**

Contains automated tests for the API and image preprocessing functionality.


# 6. Requirements

To run this project locally, install:

* Python 3.11 or a compatible Python version
* Git
* A Python virtual environment
* The packages listed in `requirements.txt`

The project was developed and tested locally on Windows using a Python virtual environment.



# 7. Installation and Setup

## Step 1: Clone or download the project

Clone the repository:

```bash
git clone <https://github.com/Hikma-codes/wildlife-ml-system.git>
```

Then move into the project directory:

```bash
cd wildlife_ml_system
```

If the project was downloaded as a ZIP file, extract it and open a terminal inside the project folder.

---

## Step 2: Create a virtual environment

On Windows:

```bash
python -m venv .venv
```

Activate the virtual environment in Git Bash:

```bash
source .venv/Scripts/activate
```

Alternatively, in Windows Command Prompt:

```cmd
.venv\Scripts\activate
```

---

## Step 3: Install dependencies

Install all required Python packages:

```bash
pip install -r requirements.txt
```

---

## Step 4: Verify the project structure

Before running the application, make sure the trained model exists:

```text
models/
├── wildlife_classifier.keras
└── class_names.json
```

The application uses these files to load the trained model and map prediction outputs to the correct animal class names.

The training and validation data should also be available under:

```text
data/raw/train/
data/raw/validation/
```

---

# 8. Running the Wildlife Classifier

The project provides a Streamlit interface for interacting with the wildlife classification system.

Start the Streamlit application using the project's Streamlit entry point:

```bash
streamlit run <STREAMLIT_FILE>
```

Replace `<STREAMLIT_FILE>` with the Streamlit application file included in the project.

After starting the application, Streamlit will provide a local URL, normally similar to:

```text
http://localhost:8501
```

Open the URL in a web browser.

The Streamlit interface allows the user to:

1. Upload a wildlife image.
2. Preview the uploaded image.
3. Submit the image for classification.
4. View the predicted wildlife class.
5. View the prediction confidence score.
6. View additional prediction information where available.

---

# 9. Prediction Workflow

The prediction workflow is:

```text
User
  |
  | Uploads wildlife image
  v
Streamlit Frontend
  |
  | Sends image request
  v
FastAPI Prediction Backend
  |
  | Validates image
  | Resizes image to 224 × 224
  v
MobileNetV2 Model
  |
  | Generates class probabilities
  v
Top Predictions Selected
  |
  v
Prediction Result
  |
  v
Streamlit Interface
```

The FastAPI backend exposes a prediction endpoint:

```text
POST /predict
```

The API:

1. Checks that the model is available.
2. Checks that class names are loaded.
3. Verifies that the uploaded file is an image.
4. Reads the uploaded image.
5. Converts it to RGB.
6. Resizes it to 224 × 224 pixels.
7. Converts the image to a NumPy array.
8. Sends the image to the trained model.
9. Calculates class probabilities.
10. Returns the predicted class and confidence.
11. Returns the top three predictions.

The API also provides:

```text
GET /
```

for basic application information,

```text
GET /health
```

for checking whether the model and class names are successfully loaded, and

```text
GET /model-info
```

for displaying model information and the supported wildlife classes.

---

# 10. Retraining Workflow

The project includes a retraining pipeline for adding new labelled wildlife images.

The retraining workflow is:

```text
New Labelled Images
        |
        v
Upload to Retraining Directory
        |
        v
Validate Image Files
        |
        v
Save / Copy Images into
Training Dataset
        |
        v
Organize by Wildlife Class
        |
        v
Preprocess and Augment Images
        |
        v
Train MobileNetV2-Based Model
        |
        v
Save Updated Model
        |
        v
Save Updated Class Names
```

New retraining data should be organized according to the animal class.

For example:

```text
data/
└── uploaded/
    └── retraining/
        ├── Bear/
        │   ├── new_bear_1.jpg
        │   └── new_bear_2.jpg
        │
        ├── Lion/
        │   ├── new_lion_1.jpg
        │   └── new_lion_2.jpg
        │
        └── Zebra/
            ├── new_zebra_1.jpg
            └── new_zebra_2.jpg
```

The class directory name is used as the label.

The retraining pipeline:

1. Checks whether the retraining directory exists.
2. Reads each class directory.
3. Validates supported image extensions.
4. Skips unsupported files.
5. Creates the corresponding class directory in the training dataset if necessary.
6. Copies valid images into the appropriate training class directory.
7. Reports the number of images successfully added.
8. Loads the training data.
9. Applies data augmentation.
10. Retrains the MobileNetV2-based classifier.
11. Saves the updated model.
12. Saves the class-name mapping.

The supported image formats are:

```text
.jpg
.jpeg
.png
.bmp
.webp
```

---

# 11. Retraining Data Preparation

Before retraining, place new labelled images in:

```text
data/uploaded/retraining/
```

Each class should have its own directory.

For example:

```text
data/uploaded/retraining/Lion/
```

contains only labelled lion images.

The retraining script validates the image file extensions and copies valid images into:

```text
data/raw/train/Lion/
```

The same process applies to all supported animal classes.

This ensures that the new data becomes part of the training dataset before retraining.

---

# 12. Running Retraining

The retraining process is handled by the retraining functionality in:

```text
src/retraining.py
```

The training process is implemented in:

```text
src/training.py
```

The model architecture is implemented in:

```text
src/model.py
```

The main retraining script is:

```text
scripts/retrain_model.py
```

The retraining process should be executed from the **project root directory** so that Python can correctly resolve the `src` package.

For example:

```bash
cd wildlife_ml_system
```

Then run the retraining script using the project-root module approach:

```bash
python -m scripts.retrain_model
```

If the script is structured as a Python module, this approach is preferred over directly running:

```bash
python scripts/retrain_model.py
```

because it ensures that the project root is correctly included in Python's module search path.

After retraining, the updated model is saved in:

```text
models/wildlife_classifier.keras
```

and the class names are saved in:

```text
models/class_names.json
```

---

# 13. Database

The project uses SQLAlchemy to manage prediction records.

The default database configuration uses SQLite:

```text
wildlife.db
```

The database stores prediction information including:

* Prediction ID
* Uploaded filename
* Predicted animal class
* Confidence score
* Timestamp

The database model is defined in:

```text
src/database.py
```

The prediction record contains:

```text
filename
predicted_class
confidence
created_at
```

The database can therefore be used to maintain a record of prediction activity.

The application is also structured to support a configurable database URL through environment configuration.

---

# 14. Model Evaluation

The trained model was evaluated using multiple evaluation metrics.

The evaluation results are stored in:

```text
results/evaluation_summary.json
results/classification_report.csv
results/confusion_matrix.csv
```

The final validation evaluation used:

* **284 validation images**
* **15 wildlife classes**

The model achieved:

| Metric              | Result |
| ------------------- | -----: |
| Validation Accuracy | 86.62% |
| Macro Precision     | 88.40% |
| Macro Recall        | 86.43% |
| Macro F1-Score      | 86.44% |
| Weighted Precision  | 88.57% |
| Weighted Recall     | 86.62% |
| Weighted F1-Score   | 86.63% |
| Validation Loss     | 0.8351 |

These results indicate that the model achieved an overall validation accuracy of approximately **86.62%** across the 15 wildlife categories.

The classification report provides class-level precision, recall, F1-score, and support.

The confusion matrix provides a detailed view of which wildlife classes were correctly classified and which classes were confused with one another.

For example, the model achieved perfect classification performance for:

* Dolphin
* Tiger
* Zebra

based on the available validation results.

Some classes were more challenging, including:

* Kangaroo
* Deer
* Dog
* Horse

The confusion matrix can be used to identify these class-level weaknesses and guide future data collection and retraining.

---

# 15. Jupyter Notebook

The main model development and evaluation notebook is:

```text
notebooks/Wildlife_ML_System.ipynb
```

The notebook documents the machine learning workflow, including:

* Dataset loading
* Data preprocessing
* Model development
* Transfer learning
* Model training
* Evaluation
* Performance metrics
* Model analysis

The notebook should be opened using Jupyter Notebook or JupyterLab.

To launch Jupyter Notebook:

```bash
jupyter notebook
```

Then open:

```text
notebooks/Wildlife_ML_System.ipynb
```

The notebook provides the reproducible machine learning development and evaluation workflow that complements the production application.

---

# 16. Automated Testing

Automated tests are provided in the:

```text
tests/
```

directory.

The test suite includes tests for:

* API functionality
* Image prediction functionality
* Image preprocessing

Run the complete test suite from the project root using:

```bash
python -m pytest
```

A successful test run should report that all available tests have passed.

The project was tested locally with the automated test suite, and the implemented tests passed successfully.

---

# 17. API Testing

The FastAPI application can also be tested using tools such as:

* FastAPI Swagger UI
* Postman
* Other API testing clients

When the FastAPI server is running locally, the interactive Swagger documentation is available through the FastAPI documentation endpoint.

The main endpoints include:

```text
GET /
GET /health
GET /model-info
POST /predict
```

The `/predict` endpoint accepts an image file and returns the predicted wildlife class, confidence score, and top three predictions.

---

# 18. Running the FastAPI Backend

Start the FastAPI backend from the project root.

The application entry point is:

```text
backend/main.py
```

A typical command is:

```bash
uvicorn backend.main:app --reload
```

The API will then be available locally.

The interactive API documentation can be accessed through:

```text
http://127.0.0.1:8000/docs
```

The health endpoint can be used to verify that the model and class names have loaded correctly:

```text
http://127.0.0.1:8000/health
```

---

# 19. Running the Complete Application

For the complete local workflow:

### Step 1: Activate the virtual environment

```bash
source .venv/Scripts/activate
```

### Step 2: Start the FastAPI backend

```bash
uvicorn backend.main:app --reload
```

### Step 3: Start the Streamlit frontend

Open a second terminal, activate the virtual environment, and run:


### Step 4: Open the Streamlit application

Open the local URL provided by Streamlit, normally:

```text
http://localhost:8501
```

### Step 5: Upload a wildlife image

Select an image from one of the supported wildlife classes.

### Step 6: Run prediction

The application sends the image through the prediction workflow and displays:

* Predicted animal
* Confidence score
* Top predictions where available

---

# 20. MLOps Workflow Summary

The complete MLOps workflow implemented in this project is:

```text
                ┌─────────────────────┐
                │   Wildlife Dataset  │
                └──────────┬──────────┘
                           │
                           v
                ┌─────────────────────┐
                │ Data Preprocessing  │
                │ & Augmentation      │
                └──────────┬──────────┘
                           │
                           v
                ┌─────────────────────┐
                │ MobileNetV2         │
                │ Transfer Learning    │
                └──────────┬──────────┘
                           │
                           v
                ┌─────────────────────┐
                │ Model Evaluation    │
                │ Accuracy / F1 /     │
                │ Precision / Recall  │
                └──────────┬──────────┘
                           │
                           v
                ┌─────────────────────┐
                │ Saved Model         │
                └──────────┬──────────┘
                           │
                           v
        ┌─────────────────────────────────────┐
        │ FastAPI Prediction Backend          │
        └──────────────────┬──────────────────┘
                           │
                           v
        ┌─────────────────────────────────────┐
        │ Streamlit User Interface             │
        └──────────────────┬──────────────────┘
                           │
                           v
                  Wildlife Prediction
                           │
                           │
                           v
              New Labelled Wildlife Data
                           │
                           v
                 Retraining Pipeline
                           │
                           v
                  Updated Training Data
                           │
                           v
                  Model Retraining
                           │
                           v
                    Updated Model
```

This workflow demonstrates the main MLOps lifecycle of:

**Data → Preprocessing → Training → Evaluation → Deployment → Prediction → New Data → Retraining**

---

# 21. Key MLOps Features

The project demonstrates the following MLOps concepts:

### Machine Learning

* Image classification
* Transfer learning
* Pre-trained MobileNetV2
* Data augmentation
* Dropout regularization
* Model evaluation

### Data Pipeline

* Structured training data
* Label-based directory organization
* Image validation
* Image resizing
* MobileNetV2 preprocessing
* Retraining data management

### Model Management

* Saved `.keras` model
* Saved class-name mapping
* Reusable model loading
* Updated model saving after retraining

### API Deployment

* FastAPI backend
* Prediction endpoint
* Health-check endpoint
* Model-information endpoint
* Input validation
* Top-3 prediction results

### User Interface

* Streamlit web application
* Image upload
* Image preview
* Prediction display
* Confidence score display

### Database

* SQLAlchemy integration
* SQLite database support
* Prediction record storage
* Timestamped prediction records

### Testing

* Automated Pytest tests
* API tests
* Preprocessing tests
* Prediction tests

### Evaluation

* Accuracy
* Loss
* Precision
* Recall
* F1-score
* Classification report
* Confusion matrix

---

# 22. Limitations and Future Improvements

Although the current system provides a complete prediction and retraining workflow, several improvements could be made in future versions.

Possible improvements include:

* Fine-tuning selected MobileNetV2 layers after initial transfer learning
* Adding early stopping and model checkpointing
* Implementing automated model versioning
* Adding automated data-quality checks
* Adding a more comprehensive retraining trigger
* Tracking model performance across different training versions
* Adding experiment tracking
* Deploying the application to a cloud platform
* Containerizing the application with Docker
* Adding authentication and access control
* Improving the database integration for production environments
* Adding more wildlife classes
* Increasing the size and diversity of the training dataset
* Adding class-balancing techniques where necessary
* Adding automated CI/CD pipelines

---

# 23. Conclusion

The Wildlife AI Classifier is an end-to-end MLOps project that demonstrates the development, evaluation, deployment, and retraining of a machine learning image-classification system.

The project uses MobileNetV2 transfer learning to classify images into 15 wildlife categories. The model achieved a validation accuracy of **86.62%** on 284 validation images, with additional evaluation using precision, recall, F1-score, loss, a classification report, and a confusion matrix.

The system provides a Streamlit interface for users to upload wildlife images and receive predictions. The FastAPI backend handles model inference and provides API endpoints for prediction, health checks, and model information.

The project also includes a retraining workflow that allows new labelled images to be organized by class, validated, added to the training dataset, preprocessed, and used to retrain the MobileNetV2-based model.

The overall system demonstrates an MLOps lifecycle from:

**Data Collection → Data Preprocessing → Model Training → Model Evaluation → Deployment → Prediction → New Data Collection → Retraining**

This provides a foundation for continuously improving the wildlife classification system as more labelled wildlife data becomes available.


# 24. Author
Hikma Hamza
