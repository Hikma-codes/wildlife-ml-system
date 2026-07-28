# Wildlife ML System

A Dockerized end-to-end wildlife image classification system that uses transfer learning with MobileNetV2 to classify wildlife images into 15 animal classes. The system provides a web-based interface for image prediction, a FastAPI backend, model evaluation tools, database integration, automated testing, and a retraining pipeline.

## Table of Contents

1. Project Overview
2. Project Objectives
3. Key Features
4. Supported Wildlife Classes
5. System Architecture
6. Project Structure
7. Machine Learning Approach
8. Model Training
9. Model Evaluation
10. Prediction Process
11. Retraining Process
12. Database Integration
13. Web Application
14. API Endpoints
15. Docker Deployment
16. Installation and Setup
17. Running the Application
18. Making a Prediction
19. Retraining the Model
20. Running Model Evaluation
21. Running Tests
22. Load Testing
23. Results and Performance
24. Model File
25. Demo Video
26. Technologies Used
27. Future Improvements
28. Author



## 1. Project Overview

The Wildlife ML System is an end-to-end machine learning application designed to identify wildlife species from uploaded images.

The project uses a convolutional neural network based on MobileNetV2 through transfer learning. A pretrained MobileNetV2 model is adapted and trained to classify wildlife images into 15 animal categories.

The completed system includes:

* A trained wildlife image classification model
* A model training notebook
* Image preprocessing
* Transfer learning using MobileNetV2
* Model evaluation
* Accuracy, loss, precision, recall, and F1-score evaluation
* Confusion matrix visualization
* FastAPI prediction backend
* Streamlit web application
* Image upload functionality
* Prediction results with confidence scores
* Top three prediction results
* SQLite database integration
* Data upload and storage functionality for retraining
* Model retraining scripts
* Docker and Docker Compose deployment
* Automated tests
* API load testing configuration
* Sample test images

The application is designed to demonstrate the complete machine learning lifecycle from model development and evaluation to deployment, prediction, data collection, and retraining.



## 2. Project Objectives

The main objectives of this project are to:

1. Develop a machine learning model capable of classifying wildlife images.
2. Apply transfer learning using a pretrained MobileNetV2 architecture.
3. Preprocess wildlife images for model training and prediction.
4. Evaluate the model using multiple performance metrics.
5. Develop a prediction API using FastAPI.
6. Develop a user-friendly web application using Streamlit.
7. Containerize the application using Docker.
8. Implement a data upload and storage workflow to support future model retraining.
9. Provide scripts for model training, evaluation, prediction, and retraining.
10. Demonstrate a complete and reproducible machine learning deployment pipeline.


## 3. Key Features

### Wildlife Image Classification

Users can upload an image of a wildlife animal through the web application. The system processes the image and uses the trained MobileNetV2-based model to predict the most likely animal class.

### Confidence Scores

The system returns the predicted animal class together with its confidence score.

The application also provides the top three predicted classes and their corresponding confidence scores.

### Web Application

The Streamlit frontend provides an accessible interface where users can:

* Upload wildlife images
* View the uploaded image
* Submit images for classification
* View the predicted wildlife class
* View the prediction confidence
* View alternative top predictions
* Access information about the machine learning system

### REST API

The FastAPI backend provides endpoints for:

* Health checking
* Model information
* Wildlife image prediction

### Model Evaluation

The project includes evaluation tools and generated evaluation results, including:

* Classification report
* Precision
* Recall
* F1-score
* Confusion matrix
* Evaluation summary

### Retraining Pipeline

The project includes a retraining workflow designed to support the addition of new wildlife images and future model improvement.

The workflow includes:

1. Uploading new training data
2. Saving uploaded data
3. Preprocessing the data
4. Adding uploaded data to the training dataset
5. Retraining the model using transfer learning
6. Saving the updated model
7. Updating the class names configuration

### Dockerized Deployment

The application is containerized using Docker and Docker Compose.

The system runs as separate services for:

* Backend API
* Frontend web application



## 4. Supported Wildlife Classes

The current trained model supports 15 wildlife classes:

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

The class names are stored in:

models/class_names.json



## 5. System Architecture

The application follows a modular architecture consisting of the following main components:

User
|
v
Streamlit Web Application
|
v
FastAPI Backend
|
v
Wildlife Classification Model
|
v
Prediction Result

The system also includes a data and retraining workflow:

New Training Data
|
v
Data Upload
|
v
Data Storage
|
v
Data Preprocessing
|
v
Model Retraining
|
v
Updated Wildlife Classification Model

The main components are:

### Frontend

The Streamlit application provides the user interface for uploading wildlife images and viewing prediction results.

### Backend

The FastAPI application receives image prediction requests, processes uploaded images, loads the trained model, and returns prediction results.

### Machine Learning Layer

The machine learning pipeline contains preprocessing, model training, prediction, evaluation, and retraining functionality.

### Database Layer

The system uses SQLite and SQLAlchemy for database operations and prediction-related data storage.

### Deployment Layer

Docker and Docker Compose are used to package and run the backend and frontend services.



## 6. Project Structure

The main project structure is:

wildlife_ml_system/

```
api/
    main.py

app/
    streamlit_app.py

backend/
    main.py

data/
    test_images/

frontend/
    app.py

locust/
    locustfile.py

models/
    class_names.json
    wildlife_classifier.keras

notebook/
    wildlife_ml_system.ipynb

results/
    classification_report.csv
    classification_report.json
    confusion_matrix.csv
    evaluation_summary.json

scripts/
    download_data.py
    retrain_model.py
    train_model.py

src/
    config.py
    database.py
    evaluation.py
    model.py
    prediction.py
    preprocessing.py
    retraining.py
    training.py

tests/
    test_api.py
    test_prediction.py
    test_preprocessing.py

visualizations/
    confusion_matrix.png

Dockerfile
docker-compose.yml
requirements.txt
pytest.ini
.env.example
.gitignore
.dockerignore
```



## 7. Machine Learning Approach

The project uses transfer learning with MobileNetV2.

MobileNetV2 is a pretrained convolutional neural network architecture that is effective for image classification while being relatively lightweight compared with larger deep learning architectures.

The pretrained model is adapted for the wildlife classification task by replacing or extending the classification component with a custom classification head corresponding to the 15 wildlife classes.

The model is trained using the project's wildlife image dataset.

The general machine learning workflow is:

1. Collect wildlife image data.
2. Organize images according to their class labels.
3. Preprocess images.
4. Resize images to 224 x 224 pixels.
5. Apply MobileNetV2-compatible preprocessing.
6. Use a pretrained MobileNetV2 model.
7. Train the custom classification layers.
8. Apply optimization techniques during training.
9. Evaluate the trained model.
10. Save the trained model.
11. Use the saved model for prediction.
12. Retrain the model when additional training data becomes available.



## 8. Model Training

The model development and training process is documented in:

notebook/wildlife_ml_system.ipynb

The training pipeline includes image preprocessing and transfer learning using MobileNetV2.

The trained model is saved as:

models/wildlife_classifier.keras

The class mapping is stored in:

models/class_names.json

The training process can also be accessed through:

scripts/train_model.py

The model is configured to classify images into 15 wildlife classes.



## 9. Model Evaluation

The model is evaluated using multiple performance metrics to provide a broader assessment of classification performance.

The evaluation process includes:

* Accuracy
* Precision
* Recall
* F1-score
* Loss
* Confusion matrix

The classification report is available at:

results/classification_report.csv

The classification report is also available in JSON format at:

results/classification_report.json

The confusion matrix values are available at:

results/confusion_matrix.csv

The overall evaluation summary is available at:

results/evaluation_summary.json

The confusion matrix visualization is available at:

visualizations/confusion_matrix.png

The model evaluation implementation is available in:

src/evaluation.py

The evaluation script is available in:

evaluation.py

The evaluation results should be interpreted alongside the size and composition of the evaluation dataset. Performance on a limited test or validation set may not fully represent performance on unseen real-world wildlife images.



## 10. Prediction Process

The prediction pipeline allows a user to provide an image and receive a predicted wildlife class.

The process is:

1. The user uploads an image.
2. The uploaded image is validated.
3. The image is converted to RGB format.
4. The image is resized to 224 x 224 pixels.
5. The image is converted into a NumPy array.
6. The image is prepared for model inference.
7. The trained MobileNetV2-based model generates class probabilities.
8. The highest-probability class is selected as the main prediction.
9. The top three predictions are identified.
10. Confidence scores are calculated.
11. The prediction result is displayed to the user.

The prediction implementation is available in:

src/prediction.py

The FastAPI prediction endpoint is implemented in:

backend/main.py

The API-based prediction functionality is also implemented through:

api/main.py



## 11. Retraining Process

The system includes a retraining workflow designed to allow new wildlife images to be incorporated into the training process.

The retraining workflow is:

1. New wildlife images are uploaded.
2. The uploaded data is stored.
3. The uploaded data is added to the training data.
4. The images are preprocessed.
5. The model is retrained using the transfer learning pipeline.
6. The updated model is evaluated.
7. The updated model is saved.
8. The class names configuration is maintained.

The retraining logic is implemented in:

src/retraining.py

The retraining script is:

scripts/retrain_model.py

The training logic is available in:

src/training.py

The model training script is:

scripts/train_model.py

This workflow allows the system to be extended with additional training data over time.



## 12. Database Integration

The project uses SQLite as the database system.

SQLAlchemy is used to manage database interactions.

The database implementation is available in:

src/database.py

The database is configured through:

src/config.py

The system is designed to support storing relevant prediction and uploaded data information as part of the application's data and retraining workflow.

The SQLite database file is intentionally excluded from the GitHub repository because it is a local runtime artifact.



## 13. Web Application

The main user-facing application is built using Streamlit.

The frontend provides:

* Wildlife image upload
* Image preview
* Prediction request
* Predicted class display
* Confidence score display
* Top three prediction display
* Wildlife classification information

The main frontend implementation is:

frontend/app.py

An additional Streamlit application implementation is available at:

app/streamlit_app.py

The deployed application can be accessed locally through:

http://localhost:8501


## 14. API Endpoints

The FastAPI backend runs on:

http://localhost:8000

### Root Endpoint

GET /

This endpoint provides basic information about the Wildlife Classification API.

### Health Endpoint

GET /health

This endpoint verifies that the backend is running correctly and that the model and class names have been loaded.

Example:

http://localhost:8000/health

Expected response structure:

{
"status": "healthy",
"model_loaded": true,
"classes_loaded": true,
"number_of_classes": 15
}

### Model Information Endpoint

GET /model-info

This endpoint provides information about the trained model, including:

* Model architecture
* Training method
* Input image size
* Number of classes
* Supported wildlife classes

Example:

http://localhost:8000/model-info

### Prediction Endpoint

POST /predict

This endpoint accepts an uploaded wildlife image and returns the predicted class and confidence information.


## 15. Docker Deployment

The system is containerized using Docker.

The Docker configuration includes:

Dockerfile

docker-compose.yml

The application consists of two main Docker services:

### Backend

The backend runs the FastAPI application on port 8000.

The backend can be accessed through:

http://localhost:8000

### Frontend

The frontend runs the Streamlit application on port 8501.

The frontend can be accessed through:

http://localhost:8501

Docker Compose is used to build and start the services together.


## 16. Installation and Setup

### Prerequisites

Before running the project, install:

* Git
* Docker Desktop
* Python 3.11 or a compatible Python version
* A modern web browser

Docker Desktop is recommended for running the complete application.

### Clone the Repository

Clone the GitHub repository:

git clone [GITHUB_REPOSITORY_URL]

Navigate into the project directory:

cd wildlife_ml_system

### Environment Configuration

Create a local environment file based on the provided example:

cp .env.example .env

On Windows, the `.env.example` file can also be copied manually and renamed to:

.env

Update the environment variables if required.

The environment configuration includes:

* Application name
* Application version
* API host
* API port
* Database URL
* Model path
* Class names path
* Image size
* Confidence threshold



## 17. Running the Application

### Using Docker Compose

Build the Docker images:

docker compose build

Start the application:

docker compose up -d

Check the running containers:

docker ps

The backend should be available at:

http://localhost:8000

The frontend should be available at:

http://localhost:8501

To check the backend health:

curl http://127.0.0.1:8000/health

To stop the application:

docker compose down

---

## 18. Making a Prediction

To make a prediction:

1. Start the Docker containers.
2. Open the Streamlit application.
3. Navigate to:

http://localhost:8501

4. Upload a wildlife image.
5. Wait for the model to process the image.
6. Review the predicted animal class.
7. Review the confidence score.
8. Review the top three predictions.

Sample prediction images are available in:

data/test_images/

The sample images include:

* Elephant
* Lion
* Panda
* Tiger
* Zebra

These images can be used to demonstrate the prediction functionality.



## 19. Retraining the Model

The project includes a retraining workflow.

The retraining process is implemented through:

scripts/retrain_model.py

The general workflow is:

1. Upload new wildlife training images.
2. Store the uploaded data.
3. Preprocess the images.
4. Add the new data to the training pipeline.
5. Retrain the model.
6. Save the updated model.
7. Evaluate the updated model.

The core retraining logic is available in:

src/retraining.py

The model training logic is available in:

src/training.py

The retraining process is designed to allow the model to improve as additional labeled wildlife images become available.



## 20. Running Model Evaluation

Model evaluation can be performed using the evaluation scripts included in the repository.

The evaluation process generates:

* Classification report
* Precision
* Recall
* F1-score
* Confusion matrix
* Evaluation summary

The generated results are stored in:

results/

The confusion matrix visualization is stored in:

visualizations/confusion_matrix.png



## 21. Running Tests

The project includes automated tests using pytest.

The test suite covers areas including:

* API functionality
* Prediction functionality
* Image preprocessing

Run the complete test suite using:

pytest

The test configuration is provided in:

pytest.ini

Individual test files include:

tests/test_api.py

tests/test_prediction.py

tests/test_preprocessing.py

Additional prediction testing scripts are also included:

test_prediction.py

test_prediction_pipeline.py



## 22. Load Testing

The project includes Locust configuration for API load testing.

The load testing configuration is located at:

locust/locustfile.py

Locust can be used to evaluate how the API performs under multiple concurrent requests.


## 23. Results and Performance

The model evaluation results are provided in the `results/` directory.

The following files contain the evaluation outputs:

* classification_report.csv
* classification_report.json
* confusion_matrix.csv
* evaluation_summary.json

The visual confusion matrix is available in:

visualizations/confusion_matrix.png

The results demonstrate the model's classification performance across the supported wildlife classes.

For a complete interpretation of the model performance, the classification report and confusion matrix should be reviewed together.

The confusion matrix helps identify which wildlife classes are correctly classified and which classes are more frequently confused with one another.

The classification report provides class-level precision, recall, and F1-score measurements.



## 24. Model File

The trained model is stored as:

models/wildlife_classifier.keras

The class mapping is stored as:

models/class_names.json

The trained model is included in the repository to allow the prediction system to be evaluated without requiring the evaluator to retrain the model from scratch.

The model uses the MobileNetV2 transfer learning approach described in the training notebook.



## 25. Demo Video

A video demonstration of the complete system will be provided through YouTube.

The demonstration will cover:

1. Opening the deployed web application.
2. Uploading a wildlife image.
3. Running a prediction.
4. Displaying the predicted wildlife class.
5. Displaying the confidence score.
6. Showing the top three predictions.
7. Demonstrating the retraining workflow.
8. Demonstrating data uploading and storage.
9. Demonstrating data preprocessing.
10. Demonstrating model retraining.
11. Showing the model evaluation results.

YouTube Demo:

[VIDEO DEMO LINK WILL BE ADDED HERE]



## 26. Technologies Used

### Programming Language

Python

### Machine Learning

TensorFlow

Keras

Scikit-learn

MobileNetV2

### Data Processing

NumPy

Pandas

Pillow

### Backend

FastAPI

Uvicorn

### Frontend

Streamlit

Plotly

### Database

SQLite

SQLAlchemy

### Deployment

Docker

Docker Compose

### Testing

Pytest

HTTPX

### Load Testing

Locust

### Visualization

Matplotlib

Seaborn



## 27. Future Improvements

Potential improvements to the Wildlife ML System include:

1. Expanding the number of wildlife classes.
2. Collecting a larger and more diverse wildlife dataset.
3. Improving model performance on visually similar animal classes.
4. Adding additional data augmentation techniques.
5. Implementing automated model versioning.
6. Adding a dedicated model monitoring system.
7. Deploying the system to a public cloud platform.
8. Adding authentication and user management.
9. Improving the retraining interface.
10. Adding automatic retraining triggers when sufficient new labeled data becomes available.
11. Adding more detailed prediction analytics.
12. Improving the system's ability to handle images outside the supported wildlife classes.



## 28. Author

Hikma Hamza

African Leadership University

BSc Software Engineering

Machine Learning Major

GitHub Repository:

[GITHUB_REPOSITORY_URL]

Demo Video:

[VIDEO DEMO LINK WILL BE ADDED HERE]
