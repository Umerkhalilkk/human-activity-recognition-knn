"""
Human Activity Recognition using K-Nearest Neighbors (KNN)

Classifies human physical activities (e.g. walking, sitting, standing)
based on accelerometer and gyroscope features from the UCI/Kaggle
Human Activity Recognition dataset.

Dataset: https://www.kaggle.com/datasets/erenaktas/human-activity-recognition
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA

# Load dataset (expected at ../data/train.csv relative to this script)
df = pd.read_csv('../data/train.csv')

# Select features and target
features = [
    'tBodyAcc-mean()-X', 'tBodyAcc-mean()-Y', 'tBodyAcc-mean()-Z',
    'tBodyGyro-mean()-X', 'tBodyGyro-mean()-Y', 'tBodyGyro-mean()-Z',
    'tBodyAcc-std()-X', 'tBodyAcc-std()-Y', 'tBodyAcc-std()-Z',
    'tBodyGyro-std()-X', 'tBodyGyro-std()-Y', 'tBodyGyro-std()-Z'
]

X = df[features]
y = df['Activity']

# Train-test split (80-20, stratified to preserve class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train KNN model
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled, y_train)

# Evaluate on test set
y_pred = knn.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy}")

# --- User input prediction ---
# Example: replace with a real 12-value observation matching `features` order
sample_input = np.array([[0.0] * 12])  # placeholder — insert real sensor values
sample_input_scaled = scaler.transform(sample_input)
predicted_activity = knn.predict(sample_input_scaled)
print(f"Predicted Activity: {predicted_activity[0]}")

# --- Visualization 1: PCA projection (2D) ---
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)
sample_pca = pca.transform(sample_input_scaled)

plt.figure(figsize=(8, 6))
for activity in y_train.unique():
    mask = y_train == activity
    plt.scatter(X_train_pca[mask, 0], X_train_pca[mask, 1], label=activity, alpha=0.6)
plt.scatter(sample_pca[:, 0], sample_pca[:, 1], color='red', s=100, label='User Input', marker='X')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('2D PCA Projection of Training Data & User Input')
plt.legend()
plt.tight_layout()
plt.savefig('pca_projection.png')
plt.show()

# --- Visualization 2: Class distribution ---
plt.figure(figsize=(8, 6))
y_train.value_counts().plot(kind='bar')
plt.xlabel('Activity')
plt.ylabel('Number of Samples')
plt.title('Sample Size / Class Distribution')
plt.tight_layout()
plt.savefig('class_distribution.png')
plt.show()
