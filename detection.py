import cv2
import numpy as np
import tensorflow as tf
import threading
import tkinter as tk
import os
from tkinter import Label, Button, Frame, Toplevel
from PIL import Image, ImageTk

# Load the trained model
cnn = tf.keras.models.load_model('improved_gesture_model.h5')

# Class names for labels
class_names = {0: "Fist", 1: "Palm", 2: "Peace", 3: "Swing", 4: "Thumbs Up"}

# Global variables
bg = None
running = False
camera = None

# Function to run the average background
def run_avg(image, aWeight):
    global bg
    if bg is None:
        bg = image.copy().astype("float")
        return
    cv2.accumulateWeighted(image, bg, aWeight)

# Function to segment the hand
def segment(image):
    global bg
    diff = cv2.absdiff(bg.astype("uint8"), image)
    _, thresholded = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(thresholded.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(cnts) == 0:
        return None
    segmented = max(cnts, key=cv2.contourArea)
    return (thresholded, segmented)

# Function to get predicted class
def get_predicted_class(roi):
    roi = cv2.resize(roi, (64, 64))
    roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
    roi = np.expand_dims(roi, axis=0)
    roi = roi / 255.0
    prediction = cnn.predict(roi)
    confidence = np.max(prediction)
    predicted_class = np.argmax(prediction)
    return predicted_class, confidence

# Function to display an image in a new window
def display_image(title, image_path):
    new_window = Toplevel()
    new_window.title(title)
    img = Image.open(image_path)
    img = ImageTk.PhotoImage(img)
    label = Label(new_window, image=img)
    label.image = img
    label.pack()

# Real-time recognition function
def start_recognition(label_video, label_prediction):
    global running, camera, bg
    running = True
    camera = cv2.VideoCapture(0)
    aWeight = 0.5
    num_frames = 0

    while running:
        ret, frame = camera.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        clone = frame.copy()
        top, right, bottom, left = 10, 350, 225, 590
        roi = frame[top:bottom, right:left]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)

        if num_frames < 30:
            run_avg(gray, aWeight)
        else:
            hand = segment(gray)
            if hand is not None:
                thresholded, segmented = hand
                cv2.drawContours(clone, [segmented + (right, top)], -1, (0, 0, 255))
                predicted_class, confidence = get_predicted_class(thresholded)
                if confidence > 0.7:
                    class_name = class_names.get(predicted_class, "Unknown")
                    label_prediction.config(text=f"Prediction: {class_name} ({confidence:.2f})")
                else:
                    label_prediction.config(text="Prediction: Uncertain")
                cv2.imshow("Thresholded", thresholded)

        cv2.rectangle(clone, (left, top), (right, bottom), (0, 255, 0), 2)
        img = cv2.cvtColor(clone, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        img = ImageTk.PhotoImage(img)
        label_video.imgtk = img
        label_video.configure(image=img)

        num_frames += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()

# Stop recognition function
def stop_recognition():
    global running, camera
    running = False
    if camera is not None:
        camera.release()
    cv2.destroyAllWindows()

# Function to build the main GUI
import tkinter as tk
from tkinter import Label
from PIL import Image, ImageTk

def build_gui():
    root = tk.Tk()
    root.title("Hand Gesture Recognition System")
    root.geometry("800x600")
    root.configure(bg="#1e1e1e")

    # Load the background image
    bg_image = Image.open("C:/Users/User/Downloads/CNN Hand Gesture Recognition New/image.png")
    bg_image = bg_image.resize((800, 600), Image.ANTIALIAS)
    bg_photo = ImageTk.PhotoImage(bg_image)

    # Create a canvas and set the background image
    canvas = tk.Canvas(root, width=800, height=600)
    canvas.pack(fill="both", expand=True)
    canvas.create_image(0, 0, image=bg_photo, anchor="nw")

    # Set the window to full screen and disable resizing
    root.attributes("-fullscreen", True)  # Set the window to full screen
    root.resizable(False, False)  # Disable resizing

    Label(root, text="Hand Gesture Recognition System", font=("Helvetica", 24, "bold"), fg="white", bg="#1e1e1e").pack(pady=20)

    buttons = [
        ("Real-Time Recognition", "#4caf50", lambda: open_real_time_recognition(root)),
        ("Confusion Matrix", "#2196f3", lambda: display_image("Confusion Matrix", "normalized_confusion_matrix.png")),
        ("Accuracy Plot", "#ff9800", lambda: display_image("Accuracy Plot", "accuracy_plot.png")),
        ("Loss Plot", "#9c27b0", lambda: display_image("Loss Plot", "loss_plot.png")),
        ("Performance Metrics", "#e91e63", lambda: display_image("Performance Metrics", "classification_report.png")),
        ("Exit", "#f44336", root.quit)
    ]

    for text, color, command in buttons:
        btn = tk.Button(
            root, text=text, font=("Helvetica", 16, "bold"), bg=color, fg="white", 
            width=20, height=1, borderwidth=2, relief="ridge", command=command
        )
        btn.pack(pady=15, padx=20)

    # Add fullscreen toggle capability
    def toggle_fullscreen(event=None):
        is_fullscreen = root.attributes("-fullscreen")
        root.attributes("-fullscreen", not is_fullscreen)
        root.bind("<F11>", toggle_fullscreen)  # Toggle fullscreen with F11 key

    root.bind("<F11>", toggle_fullscreen)

    root.mainloop()

# Function to open real-time recognition window
def open_real_time_recognition(parent):
    parent.withdraw()
    recognition_window = Toplevel()
    recognition_window.title("Real-Time Recognition")
    recognition_window.geometry("1000x800")
    recognition_window.configure(bg="#1e1e1e")

    # Set the recognition window to fullscreen
    recognition_window.attributes("-fullscreen", True)  # Set the window to full screen
    recognition_window.resizable(False, False)  # Disable resizing

    frame_video = Frame(recognition_window, bg="#ffffff", bd=2, relief="groove")
    frame_video.place(x=20, y=20, width=480, height=360)
    label_video = Label(frame_video, bg="#000000")
    label_video.pack(fill="both", expand=True)

    label_prediction = Label(recognition_window, text="Prediction: None", font=("Helvetica", 16), fg="white", bg="#1e1e1e")
    label_prediction.place(x=20, y=400)

    btn_start = Button(recognition_window, text="Start Recognition", font=("Helvetica", 14, "bold"), bg="#4caf50", fg="white",
                       command=lambda: threading.Thread(target=start_recognition, args=(label_video, label_prediction)).start())
    btn_start.place(x=520, y=450, width=400, height=50)

    btn_stop = Button(recognition_window, text="Stop Recognition", font=("Helvetica", 14, "bold"), bg="#f44336", fg="white",
                      command=stop_recognition)
    btn_stop.place(x=520, y=520, width=400, height=50)

    btn_back = Button(recognition_window, text="Back to Home", font=("Helvetica", 14, "bold"), bg="#9e9e9e", fg="white",
                      command=lambda: [recognition_window.destroy(), parent.deiconify()])
    btn_back.place(x=520, y=590, width=400, height=50)

if __name__ == "__main__":
    build_gui()