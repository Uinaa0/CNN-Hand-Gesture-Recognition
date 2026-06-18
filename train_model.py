import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import json
import os

# Create outputs directory if it does not exist
os.makedirs("outputs", exist_ok=True)

# 1. Load the landmarks dataset
dataset_path = os.path.join("outputs", "landmarks_dataset.csv")
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Error: {dataset_path} not found. Please run collect_landmarks.py first!")

df = pd.read_csv(dataset_path)

# Separate features (42 coordinates) and target (labels)
X = df.iloc[:, :42].values
y = df['label'].values

# Class labels mapping
class_names = ["Fist", "Palm", "Peace", "Swing", "Thumbs Up"]

# 2. Split dataset into train and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Loaded {len(df)} samples.")
print(f"Training shape: {X_train.shape}, Validation shape: {X_val.shape}")

# 3. Build Multi-Layer Perceptron (MLP) Model
model = Sequential([
    Dense(64, activation='relu', input_shape=(42,), kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    BatchNormalization(),
    Dropout(0.2),
    
    Dense(32, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    BatchNormalization(),
    Dropout(0.2),
    
    Dense(len(class_names), activation='softmax')
])

# 4. Compile the model
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]

# 5. Train the model
print("Training the MLP model...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# 6. Evaluate the model
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
print(f"Validation Accuracy: {val_acc * 100:.2f}%")

# 7. Predictions & Metrics
y_pred = np.argmax(model.predict(X_val), axis=1)

# Generate classification report
classification_rep = classification_report(
    y_val, 
    y_pred, 
    target_names=class_names, 
    output_dict=True
)
classification_df = pd.DataFrame(classification_rep).transpose()

# Save classification report image
fig, ax = plt.subplots(figsize=(10, 6))
ax.axis('tight')
ax.axis('off')
table = ax.table(
    cellText=classification_df.values.round(4), 
    colLabels=classification_df.columns, 
    rowLabels=classification_df.index, 
    loc='center'
)
plt.title('Classification Report')
plt.savefig(os.path.join("outputs", "classification_report.png"))
plt.close()

# Save normalized confusion matrix image
cm = confusion_matrix(y_val, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm / np.sum(cm, axis=1, keepdims=True), annot=True, fmt='.2%', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names)
plt.title('Normalized Confusion Matrix')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.savefig(os.path.join("outputs", "normalized_confusion_matrix.png"))
plt.close()

# Save loss and accuracy curves
def plot_metrics(history):
    plt.figure(figsize=(12, 6))
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join("outputs", "accuracy_plot.png"))
    plt.close()

    plt.figure(figsize=(12, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join("outputs", "loss_plot.png"))
    plt.close()

plot_metrics(history)

# Save the trained model
model.save(os.path.join("outputs", "improved_gesture_model.h5"))
print("Model saved to 'outputs/improved_gesture_model.h5'")

# Save performance metrics as JSON
metrics = {
    "confusion_matrix": cm.tolist(),
    "classification_report": classification_rep
}
with open(os.path.join("outputs", "performance_metrics.json"), "w") as f:
    json.dump(metrics, f)
print("Performance metrics saved to 'outputs/performance_metrics.json'")
