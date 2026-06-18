import os
import cv2
import numpy as np
import tensorflow as tf
import streamlit as st
from PIL import Image
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Page Configuration (Wide layout)
st.set_page_config(
    page_title="Hand Gesture Recognition System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Download hand_landmarker.task if missing
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading hand_landmarker.task model (approx. 5.6 MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    import urllib.request
    urllib.request.urlretrieve(url, MODEL_PATH)

# Cache MediaPipe detector and MLP model to prevent reloading on rerun
@st.cache_resource
def load_assets():
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)
    
    # Load model
    model = tf.keras.models.load_model(os.path.join('outputs', 'improved_gesture_model.h5'))
    return detector, model

detector, model = load_assets()

# Class names mapping
class_names = {0: "Fist", 1: "Palm", 2: "Peace", 3: "Swing", 4: "Thumbs Up"}

# Connections for skeletal rendering
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (9, 10), (10, 11), (11, 12),           # Middle
    (13, 14), (14, 15), (15, 16),          # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # Pinky
    (5, 9), (9, 13), (13, 17)              # Knuckles
]

def normalize_landmarks(landmarks):
    base_x, base_y = landmarks[0][0], landmarks[0][1]
    temp_landmarks = []
    for x, y in landmarks:
        temp_landmarks.append([x - base_x, y - base_y])
        
    max_dist = 0.0
    for x, y in temp_landmarks:
        dist = np.sqrt(x**2 + y**2)
        if dist > max_dist:
            max_dist = dist
            
    if max_dist == 0:
        max_dist = 1.0
        
    normalized = []
    for x, y in temp_landmarks:
        normalized.extend([x / max_dist, y / max_dist])
        
    return normalized

def get_predicted_class(landmarks):
    normalized = normalize_landmarks(landmarks)
    input_data = np.expand_dims(normalized, axis=0)
    prediction = model.predict(input_data, verbose=0)
    confidence = np.max(prediction)
    predicted_class = np.argmax(prediction)
    return predicted_class, confidence

# Sidebar Controls
st.sidebar.title("🎮 Dashboard Controls")
run_webcam = st.sidebar.checkbox("🎥 Start Live Webcam", value=False)
confidence_threshold = st.sidebar.slider("🎯 Confidence Threshold", min_value=0.5, max_value=0.95, value=0.7, step=0.05)

st.title("🫱 Hand Gesture Recognition System")

# Tab Layout
tab1, tab2, tab3 = st.tabs(["🎥 Live Recognition", "📊 Performance Evaluation", "📝 System Overview"])

with tab1:
    st.subheader("Real-Time Prediction Interface")
    
    col_video, col_info = st.columns([2, 1])
    
    with col_video:
        frame_placeholder = st.empty()
        if not run_webcam:
            frame_placeholder.info("Click 'Start Live Webcam' in the sidebar to launch the camera feed.")
            
    with col_info:
        st.markdown("### 🔍 Live Prediction")
        pred_label_placeholder = st.empty()
        pred_label_placeholder.markdown("### Gesture: **None**")
        
        st.markdown("---")
        st.markdown("### 💡 Gesture Guide")
        st.write("- **FIST**: Close all fingers tightly.")
        st.write("- **PALM**: Fully extend all 5 fingers.")
        st.write("- **PEACE**: Extend Index and Middle fingers, close the rest.")
        st.write("- **SWING**: Move your hand side to side.")
        st.write("- **THUMBS UP**: Make a fist and point your thumb upwards.")

    if run_webcam:
        cap = cv2.VideoCapture(0)
        try:
            while run_webcam:
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to grab webcam frame.")
                    break
                
                frame = cv2.flip(frame, 1)
                clone = frame.copy()
                h, w, _ = frame.shape
                
                # Convert to RGB for MediaPipe Tasks
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                result = detector.detect(mp_image)
                
                if result.hand_landmarks:
                    hand_landmarks = result.hand_landmarks[0]
                    landmarks_list = []
                    for lm in hand_landmarks:
                        landmarks_list.append([lm.x, lm.y])
                        
                    # Draw skeleton overlay
                    points_px = []
                    for lm in hand_landmarks:
                        px = int(lm.x * w)
                        py = int(lm.y * h)
                        points_px.append((px, py))
                        cv2.circle(clone, (px, py), 5, (0, 255, 0), -1)
                        
                    for start, end in CONNECTIONS:
                        if start < len(points_px) and end < len(points_px):
                            cv2.line(clone, points_px[start], points_px[end], (255, 0, 0), 2)
                            
                    # Get prediction
                    pred_class, confidence = get_predicted_class(landmarks_list)
                    if confidence >= confidence_threshold:
                        class_name = class_names.get(pred_class, "Unknown")
                        pred_label_placeholder.markdown(f"### Gesture: **{class_name.upper()}**  \nConfidence: **{confidence * 100:.1f}%**")
                    else:
                        pred_label_placeholder.markdown("### Gesture: **UNCERTAIN**  \nConfidence below threshold.")
                else:
                    pred_label_placeholder.markdown("### Gesture: **NO HAND DETECTED**")
                    
                # Display frame
                clone_rgb = cv2.cvtColor(clone, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(clone_rgb, channels="RGB", use_container_width=True)
                
        finally:
            cap.release()

with tab2:
    st.subheader("Model Performance & Metrics")
    
    col1, col2 = st.columns(2)
    with col1:
        accuracy_path = os.path.join("outputs", "accuracy_plot.png")
        cm_path = os.path.join("outputs", "normalized_confusion_matrix.png")
        if os.path.exists(accuracy_path):
            st.image(accuracy_path, caption="Model Training & Validation Accuracy", use_container_width=True)
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Normalized Confusion Matrix", use_container_width=True)
            
    with col2:
        loss_path = os.path.join("outputs", "loss_plot.png")
        report_path = os.path.join("outputs", "classification_report.png")
        if os.path.exists(loss_path):
            st.image(loss_path, caption="Model Training & Validation Loss", use_container_width=True)
        if os.path.exists(report_path):
            st.image(report_path, caption="Classification Report Table", use_container_width=True)

with tab3:
    st.subheader("System Overview & Landmark Mapping")
    st.markdown("""
    ### 🧠 How It Works: MediaPipe + MLP Pipeline
    
    Unlike legacy pixel-based CNN models that require background subtraction and calibration:
    
    1. **Hand Tracking (MediaPipe)**:
       The webcam stream frame is passed to **Google MediaPipe Hands**. It locates the hand and extracts **21 key landmarks** (represented by 3D coordinates `x, y, z`).
    
    2. **Landmark Normalization**:
       To make the model invariant to camera distance and hand sizes, the coordinates are:
       - **Translated**: Subtracting the wrist coordinates `(x0, y0)` from all other points to center the hand at `(0, 0)`.
       - **Scaled**: Dividing all coordinates by the maximum Euclidean distance from the wrist, scaling features to `[-1.0, 1.0]`.
       - **Flattened**: Converted into a 1D vector of **42 features** (21 landmarks × 2 dimensions).
    
    3. **Multi-Layer Perceptron (MLP)**:
       A lightweight feedforward neural network receives the 42-feature vector and outputs class probabilities for:
       - **Fist**, **Palm**, **Peace**, **Swing**, and **Thumbs Up**.
    
    This architecture achieves near-zero inference latency and works robustly under any illumination and background clutter!
    """)