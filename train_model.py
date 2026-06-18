import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import json

# Directories for dataset
train_dir = "dataset/training_set"
validation_dir = "dataset/test_set"

# Spatio-Temporal Data Augmentation
data_gen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=30,  # Reduced rotation
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)

train_data = data_gen.flow_from_directory(
    train_dir,
    target_size=(64, 64),
    batch_size=32,  # Increased for faster training if supported
    class_mode='categorical'
)


validation_data = ImageDataGenerator(rescale=1.0 / 255.0).flow_from_directory(
    validation_dir,
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# Enhanced CNN Architecture
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3), kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.3),

    Conv2D(128, (3, 3), activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.4),

    Conv2D(256, (3, 3), activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.5),

    GlobalAveragePooling2D(),
    Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    Dropout(0.5),
    Dense(len(train_data.class_indices), activation='softmax')
])

# Compile the model with Adam optimizer
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

# Callbacks for Early Stopping and Learning Rate Reduction
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
]

# Train the model
history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=50,
    callbacks=callbacks,
    verbose=1
)

# Evaluate the model
validation_loss, validation_acc = model.evaluate(validation_data, verbose=0)
print(f"Validation Accuracy: {validation_acc * 100:.2f}%")

# Classification Report and Confusion Matrix
Y_pred = model.predict(validation_data)
y_pred = np.argmax(Y_pred, axis=1)

# Generate classification report
classification_rep = classification_report(
    validation_data.classes, 
    y_pred, 
    target_names=validation_data.class_indices.keys(), 
    output_dict=True
)
classification_df = pd.DataFrame(classification_rep).transpose()

# Save classification report as an image
fig, ax = plt.subplots(figsize=(10, 6))
ax.axis('tight')
ax.axis('off')
table = ax.table(
    cellText=classification_df.values, 
    colLabels=classification_df.columns, 
    rowLabels=classification_df.index, 
    loc='center'
)
plt.title('Classification Report')
plt.savefig("classification_report.png")
plt.show()

# Confusion Matrix with Normalization
cm = confusion_matrix(validation_data.classes, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm / np.sum(cm, axis=1, keepdims=True), annot=True, fmt='.2%', cmap='Blues',
            xticklabels=train_data.class_indices.keys(),
            yticklabels=train_data.class_indices.keys())
plt.title('Normalized Confusion Matrix')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.savefig("normalized_confusion_matrix.png")
plt.show()

# Function to plot metrics
def plot_metrics(history):
    plt.figure(figsize=(12, 6))
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid()
    plt.savefig("accuracy_plot.png")
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid()
    plt.savefig("loss_plot.png")
    plt.show()

# Plot and save metrics
plot_metrics(history)

# Save model and performance metrics
model.save("improved_gesture_model.h5")
metrics = {
    "confusion_matrix": cm.tolist(),
    "classification_report": classification_report(validation_data.classes, y_pred, target_names=validation_data.class_indices.keys(), output_dict=True)
}

with open("performance_metrics.json", "w") as f:
    json.dump(metrics, f)
