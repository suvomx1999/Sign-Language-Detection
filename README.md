# ASL Sign Language Detector

This project implements a real-time American Sign Language (ASL) alphabet detector using MediaPipe for hand tracking and a Random Forest Classifier for gesture recognition.

## Setup

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Prepare Dataset:**
    *   Place your image dataset in the `data/` directory.
    *   The structure should be:
        ```
        data/
        ├── A/
        │   ├── img1.jpg
        │   ├── img2.jpg
        │   └── ...
        ├── B/
        │   ├── ...
        └── ...
        ```

## Usage

1.  **Process the Dataset:**
    Convert the images into hand landmarks.
    ```bash
    python src/preprocess_dataset.py
    ```
    This will create a `data.pickle` file containing the extracted features.

2.  **Train the Model:**
    Train the Random Forest classifier on the processed data.
    ```bash
    python src/train_model.py
    ```
    This will save the trained model to `models/model.p`.

3.  **Run Inference:**
    Start the webcam and detect signs in real-time.
    ```bash
    python src/inference.py
    ```
    Press `q` to quit the application.

## How it works

1.  **Data Collection/Input:** Uses a dataset of hand gestures.
2.  **Feature Extraction:** MediaPipe Hands extracts 21 3D landmarks per hand. We normalize these coordinates to be invariant to translation.
3.  **Classification:** A Random Forest Classifier maps the landmarks to the corresponding character.
