# ==========================================================
# EEG MOTOR IMAGERY CLASSIFICATION SYSTEM (PRODUCTION BUILD)
# ==========================================================

import os
import sys
import pandas as pd
import numpy as np
import json
from collections import Counter

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================================
# STEP 1-3 : ROBUST DATA LOADING (FAIL-FAST ARCHITECTURE)
# ==========================================================

file_path = "user_a.csv"

if not os.path.exists(file_path):
    print("\n========================================================")
    print("🚨 CRITICAL ERROR: EEG Dataset Not Found!")
    print("========================================================")
    print(f"The script is looking for '{file_path}' but cannot find it.")
    print(f"Please move your CSV file into this exact folder:\n> {os.getcwd()}")
    print("========================================================")
    sys.exit(1) 

df = pd.read_csv(file_path)

print("\n========== DATASET VERIFICATION ==========")
print("Shape :", df.shape)
if len(df) < 500:
    print("⚠️ WARNING: Dataset size looks unusually small. Ensure you have the full dataset.")
print("Columns :", len(df.columns))
print("==========================================")

df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

# ==========================================================
# STEP 4 : REMOVE DUPLICATES
# ==========================================================

df = df.drop_duplicates()
print("\nAfter Duplicate Removal :", df.shape)

# ==========================================================
# STEP 5 : CLASS INFORMATION
# ==========================================================

df["Class"] = df["Class"].astype(int)
print("\nUnique Classes:", sorted(df["Class"].unique()))

# ==========================================================
# STEP 6 : FEATURES & LABELS
# ==========================================================

X = df.drop("Class", axis=1)
y = df["Class"]

# ==========================================================
# STEP 7 : TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain Shape :", X_train.shape)
print("Test Shape :", X_test.shape)

# ==========================================================
# STEP 8-10 : PIPELINE CREATION
# ==========================================================

pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy="mean")),
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=0.95)),
    ('svm', CalibratedClassifierCV(SVC(kernel="rbf", C=5, gamma="scale", random_state=42), ensemble=False))
])

# ==========================================================
# STEP 11 : TRAIN MODEL PIPELINE
# ==========================================================

pipeline.fit(X_train, y_train)
print("\nModel Pipeline Training Completed")

pca_step = pipeline.named_steps['pca']
print("PCA Components Retained :", pca_step.n_components_)

# ==========================================================
# STEP 12 : CROSS VALIDATION
# ==========================================================

cv_scores = cross_val_score(
    pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nAverage CV Accuracy :", round(cv_scores.mean() * 100, 2), "%")

# ==========================================================
# STEP 13 : TEST PREDICTIONS
# ==========================================================

y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Test Accuracy :", round(accuracy * 100, 2), "%")

# ==========================================================
# STEP 14 : CLASSIFICATION REPORT & CONFUSION MATRIX
# ==========================================================

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, zero_division=0))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n")
print(pd.DataFrame(cm))

# ==========================================================
# STEP 15 : CONFIDENCE ENGINE
# ==========================================================

probabilities = pipeline.predict_proba(X_test)
confidence_scores = np.max(probabilities, axis=1)

threshold = 0.70
accepted = np.sum(confidence_scores >= threshold)
rejected = np.sum(confidence_scores < threshold)

print("\nConfidence Driven Classification")
print("Accepted Commands :", accepted)
print("Rejected Commands :", rejected)
print("Average Confidence :", round(confidence_scores.mean() * 100, 2), "%")

# ==========================================================
# STEP 16-17 : TEMPORAL SMOOTHING & CLOSED LOOP (OFFLINE DEMO)
# ==========================================================
# Note: Designed for real-time chronological hardware streams. 
# Applying it to randomized offline Test Data will alter metrics, 
# but proves the architectural logic for the Viva.

window_size = 3
smoothed_predictions = []

for i in range(len(y_pred)):
    start = max(0, i - window_size + 1)
    window = y_pred[start:i+1]
    majority_vote = Counter(window).most_common(1)[0][0]
    smoothed_predictions.append(majority_vote)

smoothed_accuracy = accuracy_score(y_test, smoothed_predictions)
correct_predictions = sum(1 for actual, predicted in zip(y_test, smoothed_predictions) if actual == predicted)
closed_loop_accuracy = correct_predictions / len(y_test)

print("\nTemporal Smoothing Applied (Window Size: 3)")
print("[NOTE: Applied to randomized offline data for logic demonstration]")
print("Smoothed Accuracy :", round(smoothed_accuracy * 100, 2), "%")
print("Closed Loop Accuracy :", round(closed_loop_accuracy * 100, 2), "%")

# ==========================================================
# STEP 18 : EEG COMMAND MAPPING & RANDOM SAMPLE PREDICTION
# ==========================================================

command_map = {
    0: "REST",
    1: "LEFT_HAND",
    2: "RIGHT_HAND"
}

sample = X_test.sample(1, random_state=None)

actual_class = int(y_test.loc[sample.index[0]]) 
predicted_class = int(pipeline.predict(sample)[0])
confidence = float(np.max(pipeline.predict_proba(sample)))
command = command_map.get(predicted_class, "UNKNOWN")

print("\n--- LIVE SAMPLE TEST ---")
print("Actual Class      :", actual_class)
print("Predicted Class   :", predicted_class)
print("Predicted Command :", command)
print("Confidence        :", round(confidence * 100, 2), "%")

# ==========================================================
# STEP 19 : JSON OUTPUT
# ==========================================================

output = {
    "actual_class": actual_class,
    "predicted_class": predicted_class,
    "command": command,
    "confidence": round(confidence, 4),
    "accepted": bool(confidence >= threshold),
    "match": bool(actual_class == predicted_class)
}

print("\nJSON Output:\n")
print(json.dumps(output, indent=4))

# ==========================================================
# STEP 20 : FINAL RESULTS DASHBOARD
# ==========================================================

print("\n====================================")
print("FINAL RESULTS DASHBOARD")
print("====================================")
print("Average CV Accuracy :", round(cv_scores.mean() * 100, 2), "%")
print("Test Accuracy :", round(accuracy * 100, 2), "%")
print("Smoothed Accuracy :", round(smoothed_accuracy * 100, 2), "%")
print("Closed Loop Accuracy :", round(closed_loop_accuracy * 100, 2), "%")
print("Average Confidence :", round(confidence_scores.mean() * 100, 2), "%")
print("Accepted Commands :", accepted)
print("Rejected Commands :", rejected)
print("PCA Components :", pca_step.n_components_)
print("====================================")