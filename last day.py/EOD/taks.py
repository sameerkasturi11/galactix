import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter, iirnotch, welch
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
import warnings
import json 

warnings.filterwarnings('ignore') # Hides annoying warnings to keep terminal clean

print("Loading data and applying filters... (This might take a few seconds)")

# ==========================================
# 1. Load Data
# ==========================================
file_path = r"C:\Users\AB Lab 15\Downloads\spiont3\final_epocx_128hz (1).csv"
df = pd.read_csv(file_path)

eeg_channels = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
fs = 128.0  # Sampling frequency

# ==========================================
# 2. Filters (Bandpass 1-40Hz + Notch 50Hz)
# ==========================================
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def apply_filters(data, fs):
    # Bandpass 1-40 Hz
    b, a = butter_bandpass(1.0, 40.0, fs, order=4)
    data_bp = lfilter(b, a, data, axis=0)
    
    # Notch filter 50 Hz
    nyq = 0.5 * fs
    freq = 50.0 / nyq
    b_notch, a_notch = iirnotch(freq, 30.0)
    data_filtered = lfilter(b_notch, a_notch, data_bp, axis=0)
    return data_filtered

# Apply filters to raw EEG
df[eeg_channels] = apply_filters(df[eeg_channels].values, fs)

# ==========================================
# 3. Windowing (1s window, 50% overlap)
# ==========================================
print("Extracting features and tracking timestamps...")
window_size = 128
step_size = 64 # 50% overlap
windows = []
labels = []
timestamps = [] 

for start in range(0, len(df) - window_size, step_size):
    end = start + window_size
    window_data = df[eeg_channels].iloc[start:end].values
    
    # Use the mode (most common) label/command for this window
    window_label = df['Command'].iloc[start:end].mode()[0] 
    
    # Calculate the timestamp in seconds based on the sampling rate
    timestamp = start / fs
    
    windows.append(window_data)
    labels.append(window_label)
    timestamps.append(timestamp)

windows = np.array(windows)
labels = np.array(labels)

# ==========================================
# 4. Feature Extraction (Stats + Band Power)
# ==========================================
def extract_features(window):
    features = []
    # Time-domain statistical features
    features.append(np.mean(window, axis=0))
    features.append(np.std(window, axis=0))
    features.append(np.var(window, axis=0))
    features.append(np.sqrt(np.mean(window**2, axis=0))) # RMS
    
    # Frequency-domain features (Band Power using Welch's method)
    for ch in range(window.shape[1]):
        freqs, psd = welch(window[:, ch], fs=fs, nperseg=window_size)
        delta = np.sum(psd[(freqs >= 0.5) & (freqs <= 4)])
        theta = np.sum(psd[(freqs > 4) & (freqs <= 8)])
        alpha = np.sum(psd[(freqs > 8) & (freqs <= 13)])
        beta = np.sum(psd[(freqs > 13) & (freqs <= 30)])
        gamma = np.sum(psd[(freqs > 30) & (freqs <= 45)])
        features.append([delta, theta, alpha, beta, gamma])
        
    return np.hstack(features)

X_features = np.array([extract_features(w) for w in windows])
y = labels

# ==========================================
# 5. Normalization & Class Imbalance (SMOTE)
# ==========================================
print("Balancing dataset with SMOTE...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_features)

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

print(f"Dataset ready! Training shape: {X_resampled.shape}")

# ==========================================
# 6. Model Evaluation (5-Fold CV)
# ==========================================
print("Evaluating XGBoost Model (5-Fold CV)...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
accuracies = []

le = LabelEncoder()
y_resampled_enc = le.fit_transform(y_resampled)

fold = 1
for train_index, test_index in skf.split(X_resampled, y_resampled_enc):
    X_train, X_test = X_resampled[train_index], X_resampled[test_index]
    y_train, y_test = y_resampled_enc[train_index], y_resampled_enc[test_index]
    
    cv_model = xgb.XGBClassifier(
        objective='multi:softprob',
        eval_metric='mlogloss',
        use_label_encoder=False,
        n_jobs=-1
    )
    
    cv_model.fit(X_train, y_train)
    preds = cv_model.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    print(f"  -> Fold {fold} Accuracy: {acc:.2%}")
    accuracies.append(acc)
    fold += 1

print("\n" + "="*40)
print(f"🏆 FINAL AVERAGE ACCURACY: {np.mean(accuracies):.2%} (+/- {np.std(accuracies):.2%})")
print("="*40 + "\n")

# ==========================================
# 7. Train Final Model on 100% of Data
# ==========================================
print("Training Final Model on the total dataset...")
final_model = xgb.XGBClassifier(
    objective='multi:softprob',
    eval_metric='mlogloss',
    use_label_encoder=False,
    n_jobs=-1
)
# Train on the entire SMOTE-balanced dataset
final_model.fit(X_resampled, y_resampled_enc)

# ==========================================
# 8. Generate JSON Output with Threshold
# ==========================================
print("Generating formatted JSON file...")

CONFIDENCE_THRESHOLD = 0.80

# Predict on X_scaled (the COMPLETE, original, real chronological data)
probabilities = final_model.predict_proba(X_scaled)

confidences = np.max(probabilities, axis=1)
predicted_indices = np.argmax(probabilities, axis=1)
predicted_labels = le.inverse_transform(predicted_indices)

json_output = []

for i in range(len(predicted_labels)):
    raw_confidence = round(float(confidences[i]), 4)
    raw_command = predicted_labels[i]
    
    # --- APPLYING THE THRESHOLD ---
    if raw_confidence >= CONFIDENCE_THRESHOLD:
        final_command = raw_command
    else:
        final_command = "Neutral" # Overrides weak predictions
        
    record = {
        "sample_id": i + 1,  
        "timestamp": float(timestamps[i]), 
        "command": final_command,
        "confidence": raw_confidence
    }
    json_output.append(record)

# Save the final file
json_path = r"C:\Users\AB Lab 15\Downloads\spiont3\final_commands.json"
with open(json_path, "w") as f:
    json.dump(json_output, f, indent=4)

print(f"✅ Successfully saved {len(json_output)} commands to: {json_path}\n")

# Print the JSON directly to the terminal
print("Here is your JSON output:")
print(json.dumps(json_output, indent=4))