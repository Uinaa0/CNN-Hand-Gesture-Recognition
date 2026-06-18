# Hand Gesture Recognition System

This repository contains a real-time hand gesture recognition system. The system uses Google MediaPipe Hands to detect 21 skeletal hand landmark coordinates from a webcam stream, normalizes those coordinates, and classifies the gestures using a Multi-Layer Perceptron (MLP) neural network.

The web-based dashboard is built with Streamlit and provides real-time webcam prediction and model evaluation graphs.

---

## System Architecture

The hand gesture recognition pipeline consists of three main stages:

1. **Hand Tracking and Keypoint Extraction**: 
   A camera frame is processed by MediaPipe Tasks Hand Landmarker. It identifies the hand bounds and extracts 21 joint landmark coordinates (x, y, z).
   
2. **Landmark Normalization**:
   To ensure the classifier is invariant to camera distance, hand scale, and translation across the frame:
   - **Translation**: The wrist coordinate (landmark 0) is subtracted from all other 20 landmarks, centering the hand coordinates around the origin (0, 0).
   - **Scale**: All coordinates are divided by the maximum Euclidean distance of any landmark from the wrist, scaling features to a [-1.0, 1.0] range.
   - **Flattening**: The coordinates are flattened into a 1D vector of 42 features (21 landmarks x 2 dimensions: x, y).

3. **Classification**:
   A lightweight Multi-Layer Perceptron (MLP) receives the 42-feature vector and outputs class probabilities for 5 hand gestures: Fist, Palm, Peace, Swing, and Thumbs Up.

---

## Directory Structure

- **collect_landmarks.py**: Interactive utility script to record gesture landmarks from your webcam.
- **train_model.py**: Training script that loads coordinates, trains the MLP classifier, and exports evaluation charts.
- **detection.py**: Streamlit dashboard app providing live recognition and performance visualization.
- **hand_landmarker.task**: Pre-trained Google MediaPipe Hand Landmarker model file.
- **requirements.txt**: Python package dependencies.
- **dataset/**: Legacy image dataset folders (optional).
- **outputs/**: Directory containing all generated model artifacts:
  - **landmarks_dataset.csv**: Recorded hand keypoints coordinate dataset.
  - **improved_gesture_model.h5**: Trained MLP model weights.
  - **accuracy_plot.png**, **loss_plot.png**: Training logs visualization charts.
  - **normalized_confusion_matrix.png**: Confusion matrix performance evaluation.
  - **classification_report.png**: Classification precision, recall, and f1-score report table.
  - **performance_metrics.json**: Numerical metrics summary in JSON.

---

## Setup and Run Instructions

### 1. Installation
Create and activate a virtual environment, then install the package dependencies:

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows Powershell)
.venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 2. Record Landmarks Dataset
To train the classifier on your own hand gestures, run the collection script:

```bash
python collect_landmarks.py
```
Instructions:
- Hold your hand in front of the camera. The skeletal joints overlay will appear once detected.
- Press 's' to start recording. Move your hand slightly to capture different angles and distances.
- Repeat the recording (300 samples per gesture) for each of the 5 classes: Fist, Palm, Peace, Swing, and Thumbs Up.
- The dataset will be automatically exported to outputs/landmarks_dataset.csv.

### 3. Train the Model
Train the MLP classifier on your recorded coordinates:

```bash
python train_model.py
```
This script will split the dataset, train the MLP classifier, print validation metrics, and save evaluation plots to the directory.

### 4. Launch the Recognition Dashboard
Launch the web-based recognition interface:

```bash
streamlit run detection.py
```
This will open your default browser to http://localhost:8501. Activate the webcam checkbox in the sidebar to start live prediction.
