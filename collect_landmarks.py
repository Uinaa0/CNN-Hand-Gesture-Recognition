import os
import cv2
import csv
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Download Model Asset if needed
MODEL_PATH = "hand_landmarker.task"
def download_model_if_needed():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand_landmarker.task (approx. 5.6 MB)...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, MODEL_PATH)
        print("Download complete!")

download_model_if_needed()

# Initialize MediaPipe Tasks Hand Landmarker
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# Gesture classes and settings
CLASSES = ["fist", "palm", "peace", "swing", "thumbs_up"]
SAMPLES_PER_CLASS = 300

# Landmark connections for skeleton rendering
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (9, 10), (10, 11), (11, 12),           # Middle
    (13, 14), (14, 15), (15, 16),          # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # Pinky
    (5, 9), (9, 13), (13, 17)              # Knuckles
]

def normalize_landmarks(landmarks):
    # Center relative to wrist (landmark 0)
    base_x, base_y = landmarks[0][0], landmarks[0][1]
    temp_landmarks = []
    for x, y in landmarks:
        temp_landmarks.append([x - base_x, y - base_y])
        
    # Scale based on max distance from wrist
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

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("\n--- Hand Landmark Collector ---")
    print("Press 's' to start recording current gesture class.")
    print("Press 'q' to quit.")

    all_records = []
    current_class_idx = 0
    collecting = False
    samples_collected = 0

    while current_class_idx < len(CLASSES):
        class_name = CLASSES[current_class_idx]
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture image from camera.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Process frame with MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = detector.detect(mp_image)

        # Draw hand skeleton if landmarks are found
        hand_found = False
        landmarks_list = []
        if result.hand_landmarks:
            hand_found = True
            hand_landmarks = result.hand_landmarks[0]
            
            # Extract keypoint coordinates
            for lm in hand_landmarks:
                landmarks_list.append([lm.x, lm.y])
                
            # Draw skeletal lines
            points_px = []
            for lm in hand_landmarks:
                px = int(lm.x * w)
                py = int(lm.y * h)
                points_px.append((px, py))
                cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)
                
            for start, end in CONNECTIONS:
                if start < len(points_px) and end < len(points_px):
                    cv2.line(frame, points_px[start], points_px[end], (255, 0, 0), 2)

        # Status text rendering
        cv2.putText(frame, f"Class to record: {class_name.upper()}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if collecting:
            if hand_found:
                # Save normalized keypoints
                normalized = normalize_landmarks(landmarks_list)
                all_records.append(normalized + [current_class_idx])
                samples_collected += 1
                
            cv2.putText(frame, f"Recording: {samples_collected}/{SAMPLES_PER_CLASS}", (10, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            if samples_collected >= SAMPLES_PER_CLASS:
                print(f"Recorded {SAMPLES_PER_CLASS} samples for class '{class_name}'.")
                collecting = False
                samples_collected = 0
                current_class_idx += 1
        else:
            cv2.putText(frame, "Press 's' to start recording.", (10, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Hand Landmark Collector", frame)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s') and not collecting:
            print(f"Starting collection for class '{class_name}'...")
            collecting = True
            
        elif key == ord('q'):
            print("Quitting...")
            break

    cap.release()
    cv2.destroyAllWindows()

    if all_records:
        os.makedirs("outputs", exist_ok=True)
        output_csv = os.path.join("outputs", "landmarks_dataset.csv")
        print(f"\nWriting dataset to {output_csv}...")
        with open(output_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            # 42 coordinates + 1 label
            header = [f"lm_{i}_{coord}" for i in range(21) for coord in ['x', 'y']] + ["label"]
            writer.writerow(header)
            writer.writerows(all_records)
        print(f"Successfully collected {len(all_records)} samples. Dataset saved!")
    else:
        print("No samples recorded.")

if __name__ == "__main__":
    main()
