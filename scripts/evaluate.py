# Import necessary modules for evaluation
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np


# Function to evaluate classical ML models

def evaluate_classical(clf, X_test, y_test):
    """
    Evaluate a classical machine learning model (e.g., Random Forest).
    
    Steps:
    1. Flatten each test feature array because classical ML models expect 1D feature vectors.
    2. Predict labels using the trained classifier.
    3. Print a detailed classification report (precision, recall, F1-score for each class).
    4. Print the confusion matrix to visualize misclassifications.
    """
    # Flatten features into 1D arrays
    X_test_flat = [x.flatten() for x in X_test]
    
    # Make predictions
    y_pred = clf.predict(X_test_flat)
    
    # Print classification report
    print(classification_report(y_test, y_pred))
    
    # Print confusion matrix
    print(confusion_matrix(y_test, y_pred))



# Function to evaluate deep learning models

def evaluate_dl(model, X_test, y_test):
    """
    Evaluate a deep learning model (e.g., CNN).
    
    Steps:
    1. Use the model's built-in evaluate function to compute loss and accuracy on test data.
    2. Print the test accuracy as a percentage for easier understanding.
    """
    # Evaluate the model on test data
    loss, acc = model.evaluate(X_test, y_test)
    
    # Display test accuracy in percentage
    print(f"Test Accuracy: {acc*100:.2f}%")
