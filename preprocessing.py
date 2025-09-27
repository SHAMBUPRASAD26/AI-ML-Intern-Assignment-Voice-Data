
# preprocessing.py


# Imports
from scripts.load_data import load_ravdess
from scripts.features import extract_mfccs, extract_melspectrograms, extract_chroma
from scripts.models import build_cnn
from scripts.evaluate import evaluate_classical, evaluate_dl
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
import os


# Step 1: Load Data

print("Loading RAVDESS dataset...")
data, labels = load_ravdess()  # Returns list of audio arrays and corresponding labels
print(f"Loaded {len(data)} audio files.")


# Step 2: Feature Extraction

# Extract MFCC features for classical ML
print("Extracting MFCC features...")
mfcc_features = extract_mfccs(data)  # List of arrays, flattened

# Extract Chroma features for classical ML
print("Extracting Chroma features...")
chroma_features = extract_chroma(data)

# Extract Mel-spectrogram features for CNN input
print("Extracting Mel-spectrogram features...")
mel_features = extract_melspectrograms(data)  # Shape: (num_samples, n_mels, max_len, 1)


# Step 3: Combine MFCC + Chroma for Random Forest

# Concatenate MFCC and Chroma features for classical ML
X_classical = np.hstack([mfcc_features, chroma_features])
y = np.array(labels)
print("Combined MFCC + Chroma features shape:", X_classical.shape)


# Step 4: Random Forest

# Split data into train/test for classical ML
X_train, X_test, y_train, y_test = train_test_split(
    X_classical, y, test_size=0.2, random_state=42, shuffle=True
)

print("Training Random Forest on MFCC + Chroma features...")
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Evaluate Random Forest performance
print("Evaluating Random Forest...")
evaluate_classical(clf, X_test, y_test)


# Step 4a: Random Forest Feature Importance Plot

importances = clf.feature_importances_
plt.figure(figsize=(12,4))
plt.bar(range(len(importances)), importances)
plt.title("Random Forest Feature Importance")
plt.xlabel("Feature Index")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig("rf_feature_importance.png")
plt.close()
print("Random Forest feature importance saved as 'rf_feature_importance.png'")


# Step 5: CNN - Deep Learning

# Convert labels to 0-based index for CNN (TensorFlow categorical encoding)
y_zero_indexed = y - 1
y_categorical = tf.keras.utils.to_categorical(y_zero_indexed, num_classes=8)

# Split data into train/test for CNN
X_train_dl, X_test_dl, y_train_dl, y_test_dl = train_test_split(
    mel_features, y_categorical, test_size=0.2, random_state=42, shuffle=True
)

print("Building CNN model...")
cnn_model = build_cnn(input_shape=mel_features.shape[1:], num_classes=8)

print("Training CNN model...")
history = cnn_model.fit(
    X_train_dl, y_train_dl,
    epochs=20,
    batch_size=32,
    validation_data=(X_test_dl, y_test_dl)
)

print("Evaluating CNN model...")
evaluate_dl(cnn_model, X_test_dl, y_test_dl)


# Step 6: Save CNN model

model_path = "cnn_model.h5"
cnn_model.save(model_path)
print(f"CNN model saved as '{model_path}'!")


# Step 7: Plot CNN training metrics

# Plot training vs validation accuracy
plt.figure(figsize=(10,4))
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('CNN Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig("cnn_accuracy.png")
plt.close()

# Plot training vs validation loss
plt.figure(figsize=(10,4))
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('CNN Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.savefig("cnn_loss.png")
plt.close()

print("CNN training metrics saved as 'cnn_accuracy.png' and 'cnn_loss.png'")
