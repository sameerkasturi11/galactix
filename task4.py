import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.decomposition import FastICA
from scipy.signal import butter, filtfilt, welch
from scipy.stats import kurtosis

print("--- BCI MODEL EVALUATION DASHBOARD ---")

# --- 1. RECREATE THE MODEL ARCHITECTURE ---
# PyTorch needs the exact "blueprint" to load your saved weights into
class Advanced_BCI_Net(nn.Module):
    def __init__(self, num_classes):
        super(Advanced_BCI_Net, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(14, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.lstm = nn.LSTM(32, 64, batch_first=True)
        self.psd_fc = nn.Sequential(
            nn.Linear(28, 32),
            nn.ReLU()
        )
        self.fc_final = nn.Linear(96, num_classes)
        
    def forward(self, seq, psd):
        seq = seq.permute(0, 2, 1) 
        seq = self.cnn(seq)        
        seq = seq.permute(0, 2, 1) 
        _, (hn, _) = self.lstm(seq)
        seq_features = hn[-1]      
        psd_features = self.psd_fc(psd) 
        combined = torch.cat((seq_features, psd_features), dim=1) 
        return self.fc_final(combined)

# --- 2. RE-LOAD AND SPLIT THE DATA ---
# We must use the exact same random_state=42 so we test on the UNSEEN data
def clean_eeg(df):
    eeg_cols = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
    def filter_signal(data, low=0.5, high=40.0, fs=256):
        nyq = 0.5 * fs
        b, a = butter(4, [low/nyq, high/nyq], btype='band')
        return filtfilt(b, a, data)
    for col in eeg_cols:
        df[col] = filter_signal(df[col])
        
    raw_data = df[eeg_cols].values
    ica = FastICA(n_components=14, random_state=42, max_iter=500)
    sources = ica.fit_transform(raw_data)
    kurt = np.abs(kurtosis(sources, axis=0))
    sources[:, np.argmax(kurt)] = 0 
    df[eeg_cols] = ica.inverse_transform(sources)
        
    scaler = RobustScaler()
    df[eeg_cols] = scaler.fit_transform(df[eeg_cols])
    return df

def get_psd_features(window, fs=256):
    features = []
    for ch in range(window.shape[1]):
        freqs, psd = welch(window[:, ch], fs=fs, nperseg=128)
        features.extend([np.mean(psd[(freqs >= 8) & (freqs <= 12)]), np.mean(psd[(freqs >= 13) & (freqs <= 30)])])
    return np.array(features)

def create_windows(df, window_size=128, stride=64):
    X_seq, X_psd, y = [], [], []
    eeg_cols = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
    target_col = 'Command' if 'Command' in df.columns else 'Label'

    for i in range(0, len(df) - window_size, stride):
        window_df = df.iloc[i:i+window_size]
        if window_df['Confidence'].mean() < 0.85: continue 
        window = window_df[eeg_cols].values
        X_seq.append(window)
        X_psd.append(get_psd_features(window))
        y.append(window_df[target_col].mode()[0])
    return np.array(X_seq), np.array(X_psd), np.array(y)

print("Preparing testing data...")
df = pd.read_csv('final_epocx.csv')
df = clean_eeg(df)
X_seq, X_psd, y_labels = create_windows(df)

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y_labels)

# We only want the X_test and y_test to evaluate the model fairly!
_, X_seq_test, _, X_psd_test, _, y_test = train_test_split(
    X_seq, X_psd, y_encoded, test_size=0.2, shuffle=True, stratify=y_encoded, random_state=42
)

# --- 3. LOAD THE SAVED MODEL ---
model_path = os.path.join("bci_saved_models", "advanced_bci_model.pth")
if not os.path.exists(model_path):
    print(f"Error: Could not find {model_path}. Make sure task4.py finished running!")
    exit()

print(f"Loading trained weights from: {model_path}...")
model = Advanced_BCI_Net(num_classes=len(encoder.classes_))
model.load_state_dict(torch.load(model_path))
model.eval() # Set model to "Prediction Mode"

# --- 4. RUN PREDICTIONS ---
print("Running test data through the neural network...\n")
with torch.no_grad():
    seq_tensor = torch.tensor(X_seq_test, dtype=torch.float32)
    psd_tensor = torch.tensor(X_psd_test, dtype=torch.float32)
    
    # Get the network's predictions
    outputs = model(seq_tensor, psd_tensor)
    predictions = torch.argmax(outputs, dim=1).numpy()

# --- 5. PRINT REPORT & PLOT ---
print("================ CLASSIFICATION REPORT ================")
print(classification_report(y_test, predictions, target_names=encoder.classes_))
print("=======================================================")

# Generate a visual Confusion Matrix
cm = confusion_matrix(y_test, predictions)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.title("Level 2 BCI Model - Confusion Matrix")
plt.ylabel('Actual Brain Command')
plt.xlabel('Predicted Command by AI')
plt.tight_layout()
plt.show()