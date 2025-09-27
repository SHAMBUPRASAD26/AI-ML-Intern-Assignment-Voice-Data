from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras import layers, models
import tensorflow as tf


# Function to train a Random Forest classifier

def train_random_forest(X_train, y_train):
    """
    Train a classical Random Forest classifier on flattened feature vectors.
    
    Parameters:
    - X_train: list or array of feature arrays (e.g., MFCCs or Chroma)
    - y_train: corresponding integer labels for training
    
    Steps:
    1. Flatten each feature array to 1D because Random Forest requires 1D input.
    2. Initialize Random Forest with 100 trees (estimators).
    3. Fit the model on the training data.
    
    Returns:
    - clf: trained Random Forest classifier
    """
    # Flatten 2D feature arrays to 1D vectors
    X_train_flat = [x.flatten() for x in X_train]
    
    # Initialize Random Forest
    clf = RandomForestClassifier(n_estimators=100)
    
    # Train model
    clf.fit(X_train_flat, y_train)
    
    return clf



# Function to build a CNN model

def build_cnn(input_shape, num_classes):
    """
    Build a simple Convolutional Neural Network (CNN) for audio classification.
    
    Parameters:
    - input_shape: shape of the input data (n_mels, time_frames, 1)
    - num_classes: number of emotion classes to predict
    
    Architecture:
    1. Conv2D layer with 32 filters, 3x3 kernel, ReLU activation
    2. MaxPooling layer with 2x2 pool size
    3. Conv2D layer with 64 filters, 3x3 kernel, ReLU activation
    4. MaxPooling layer with 2x2 pool size
    5. Flatten layer to convert 2D feature maps to 1D vector
    6. Dense layer with 128 neurons, ReLU activation
    7. Output Dense layer with 'num_classes' neurons and softmax activation
    
    The model is compiled with:
    - Optimizer: Adam
    - Loss: Categorical crossentropy
    - Metric: Accuracy
    """
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    return model
