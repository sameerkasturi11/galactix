import numpy as np
import pandas as pd
import json
import warnings
from scipy.signal import butter, lfilter, iirnotch, welch
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import xgboost as xgb
from tqdm import tqdm
from collections import deque
from scipy import stats

warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
WINDOW_SIZE = 128
STEP_SIZE = 64          # 50% Overlap
STABLE_COUNT = 4        # Voting window for temporal stability
CONFIDENCE_THRESHOLD = 0.80
FILE_PATH = r"C:\Users\AB Lab 15\Downloads\spiont3\final_epocx_128hz (1).csv"
OUTPUT_PATH = r"C:\Users\AB Lab 15\Downloads\spiont3\final_commands_per_sample.json"
FS = 128.0

print("Initializing Thesis-Grade BCI Middleware Pipeline...")

# 1. Load Data
df = pd.read_csv(FILE_PATH)
eeg_channels = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']

# 2. Digital Filtering Functions
def apply_filters(data, fs=FS):
    # A. Notch Filter (Remove 50Hz Power Line Interference)
    b_notch, a_notch = iirnotch(w0=50.0, Q=30.0, fs=fs)
    data = lfilter(b_notch, a_notch, data, axis=0)
    
    # B. Bandpass Filter (Keep 0.5Hz - 45Hz)
    lowcut = 0.5
    highcut = 45.0
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(N=4, Wn=[low, high], btype='band')
    data = lfilter(b, a, data, axis=0)
    
    return data

# Apply filters before windowing
print("Applying Bandpass & Notch Filters...")
df[eeg_channels] = apply_filters(df[eeg_channels].values, fs=FS)

# 3. Feature Extraction (Welch PSD + Stats)
def extract_features(window):
    mean_val = np.mean(window, axis=0)
    std_val = np.std(window, axis=0)
    rms_val = np.sqrt(np.mean(window**2, axis=0))
    
    freq_bands = []
    for ch in range(window.shape[1]):
        freqs, psd = welch(window[:, ch], fs=FS, nperseg=WINDOW_SIZE)
        delta = np.sum(psd[(freqs >= 0.5) & (freqs <= 4)])
        theta = np.sum(psd[(freqs > 4) & (freqs <= 8)])
        alpha = np.sum(psd[(freqs > 8) & (freqs <= 13)])
        beta = np.sum(psd[(freqs > 13) & (freqs <= 30)])
        gamma = np.sum(psd[(freqs > 30) & (freqs <= 45)])
        freq_bands.append([delta, theta, alpha, beta, gamma])
        
    return np.hstack([mean_val, std_val, rms_val, np.array(freq_bands).flatten()])

# 4. Windowing
print("Processing windows...")
windows, labels, timestamps = [], [], []
for start in range(0, len(df) - WINDOW_SIZE, STEP_SIZE):
    end = start + WINDOW_SIZE
    windows.append(df[eeg_channels].iloc[start:end].values)
    labels.append(df['Command'].iloc[start:end].mode()[0])
    timestamps.append(start / FS)

X = np.array([extract_features(w) for w in windows])
le = LabelEncoder()
y = le.fit_transform(labels)

# 5. Temporal Split (Stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Scaler & SMOTE
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_train_scaled, y_train)

# 7. Train & Validate
model = xgb.XGBClassifier(n_jobs=-1).fit(X_res, y_res)
print("\n--- Scientific Validation Report ---")
print(classification_report(y_test, model.predict(X_test_scaled), target_names=le.classes_))

# 8. Middleware Inference (Per-Sample Output)
print("\nGenerating Middleware Per-Sample JSON...")
all_X_scaled = scaler.transform(X)
probs = model.predict_proba(all_X_scaled)
preds = np.argmax(probs, axis=1)
confs = np.max(probs, axis=1)

# Apply Temporal Voting for stability
refined_preds = []
voting_buffer = deque(maxlen=STABLE_COUNT)
for p in preds:
    voting_buffer.append(p)
    vote = stats.mode(voting_buffer, keepdims=True)[0][0]
    refined_preds.append(vote)

json_output = []
for i in tqdm(range(len(refined_preds)), desc="Writing JSON"):
    # Confidence filter to ensure high-quality commands
    if confs[i] >= CONFIDENCE_THRESHOLD:
        record = {
            "sample_id": i + 1,
            "timestamp": round(float(timestamps[i]), 3),
            "command": le.inverse_transform([refined_preds[i]])[0],
            "confidence": round(float(confs[i]), 4)
        }
        json_output.append(record)

with open(OUTPUT_PATH, "w") as f:
    json.dump(json_output, f, indent=4)

print(f"\n✅ SUCCESS! Saved {len(json_output)} filtered records to: {OUTPUT_PATH}")