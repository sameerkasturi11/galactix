import os
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.decomposition import FastICA
from scipy.signal import butter, filtfilt, welch
from scipy.stats import kurtosis

print("=== BCI MASTER PIPELINE: LEVEL 4 (REAL-TIME STREAMING INFERENCE) ===")

# --- 1. DIRECTORY SETUP ---
BASE_DIR = r"C:\Users\AB Lab 15\Downloads\spiont3"
OUTPUT_DIR = os.path.join(BASE_DIR, "bci_project_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 2. DATA PROCESSING & CLEANING ---
def clean_eeg(df):
    print("Applying Bandpass Filter & FastICA...")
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
        theta = np.mean(psd[(freqs >= 4) & (freqs <= 8)])
        alpha = np.mean(psd[(freqs >= 8) & (freqs <= 12)])
        beta = np.mean(psd[(freqs >= 13) & (freqs <= 30)])
        gamma = np.mean(psd[(freqs >= 30) & (freqs <= 40)])
        features.extend([theta, alpha, beta, gamma])
    return np.array(features)

def create_windows(df, window_size=256, stride=32):
    X_seq, X_psd, y = [], [], []
    eeg_cols = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
    target_col = 'Command' if 'Command' in df.columns else 'Label'

    for i in range(0, len(df) - window_size, stride):
        window_df = df.iloc[i:i+window_size]
        if window_df['Confidence'].mean() < 0.85:
            continue 
        window = window_df[eeg_cols].values
        X_seq.append(window)
        X_psd.append(get_psd_features(window))
        y.append(window_df[target_col].mode()[0])
        
    return np.array(X_seq), np.array(X_psd), np.array(y)

# --- 3. LEVEL 3.2 NEURAL NETWORK (ANTI-OVERFITTING) ---
class Advanced_BCI_Net(nn.Module):
    def __init__(self, num_classes):
        super(Advanced_BCI_Net, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(14, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.5) 
        )
        self.lstm = nn.LSTM(128, 128, num_layers=2, batch_first=True, dropout=0.5) 
        self.psd_fc = nn.Sequential(nn.Linear(56, 64), nn.ReLU(), nn.Dropout(0.5))
        self.fc_final = nn.Linear(192, num_classes)
        
    def forward(self, seq, psd):
        seq = seq.permute(0, 2, 1) 
        seq = self.cnn(seq)        
        seq = seq.permute(0, 2, 1) 
        _, (hn, _) = self.lstm(seq)
        combined = torch.cat((hn[-1], self.psd_fc(psd)), dim=1) 
        return self.fc_final(combined)

# --- 4. REAL-TIME RING BUFFER CLASS ---
class LiveEEGBuffer:
    def __init__(self, window_size=256):
        self.buffer = []
        self.window_size = window_size

    def add_tick(self, row):
        self.buffer.append(row)
        if len(self.buffer) > self.window_size:
            self.buffer.pop(0) # Remove oldest data (First In, First Out)

    def is_ready(self):
        return len(self.buffer) == self.window_size

    def get_window(self):
        return np.array(self.buffer)

if __name__ == "__main__":
    print("\nLoading and Preparing Data...")
    csv_path = os.path.join(BASE_DIR, 'final_epocx.csv')
    df = pd.read_csv(csv_path)
    
    target_col = 'Command' if 'Command' in df.columns else 'Label'
    class_counts = df[target_col].value_counts()
    
    # Keep baseline pruning for stability
    valid_classes = class_counts[class_counts >= 20].index
    if len(valid_classes) > 1: df = df[df[target_col].isin(valid_classes)]
    
    df = clean_eeg(df)
    X_seq, X_psd, y_labels = create_windows(df, window_size=256, stride=32)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y_labels)
    num_classes = len(encoder.classes_)
    print(f"Tracking {num_classes} Commands: {encoder.classes_}")

    X_train_seq, X_test_seq, X_train_psd, X_test_psd, y_train, y_test = train_test_split(
        X_seq, X_psd, y_encoded, test_size=0.2, shuffle=True, stratify=y_encoded, random_state=42
    )

    train_data = torch.utils.data.TensorDataset(
        torch.tensor(X_train_seq, dtype=torch.float32), 
        torch.tensor(X_train_psd, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    loader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)

    class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
    model = Advanced_BCI_Net(num_classes=num_classes)
    optimizer = optim.Adam(model.parameters(), lr=0.00005) 
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))

    epochs = 80 # Reduced slightly so you get to the live demo faster
    model_save_path = os.path.join(OUTPUT_DIR, 'advanced_bci_model.pth')

    print("\nStarting Model Training...")
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for seq_data, psd_data, target in loader:
            optimizer.zero_grad()
            loss = criterion(model(seq_data, psd_data), target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {epoch_loss / len(loader):.4f}")
    
    torch.save(model.state_dict(), model_save_path)

    # --- THE LEVEL 4 REAL-TIME SIMULATION DEMO ---
    print("\n" + "="*50)
    print("🚀 INITIATING REAL-TIME BCI INFERENCE ENGINE")
    print("="*50)
    
    model.eval()
    live_buffer = LiveEEGBuffer(window_size=256)
    eeg_cols = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
    
    # We will simulate a live stream using a chunk of the unseen test data
    simulated_live_data = df.iloc[-1000:] # Grab the last 1000 raw rows
    
    inference_count = 0
    with torch.no_grad():
        for index, row in simulated_live_data.iterrows():
            # 1. Hardware Stream: Add 1 tick of data (simulating 1/256th of a second)
            live_buffer.add_tick(row[eeg_cols].values)
            
            # 2. Logic Gate: Only predict if we have a full second of thought AND don't predict every single millisecond
            if live_buffer.is_ready() and index % 32 == 0: 
                window = live_buffer.get_window()
                
                # Extract live frequencies
                live_psd = get_psd_features(window)
                
                # Format for PyTorch
                seq_tensor = torch.tensor([window], dtype=torch.float32)
                psd_tensor = torch.tensor([live_psd], dtype=torch.float32)
                
                # Millisecond Inference
                start_time = time.time()
                output = model(seq_tensor, psd_tensor)
                prediction_idx = torch.argmax(output, dim=1).item()
                prediction_cmd = encoder.classes_[prediction_idx]
                latency = (time.time() - start_time) * 1000 # Convert to ms
                
                actual_cmd = row[target_col]
                
                # UI formatting for the terminal
                match = "✅" if prediction_cmd == actual_cmd else "❌"
                print(f"[LIVE STREAM] Latency: {latency:.2f}ms | Detected Thought: {prediction_cmd:<15} {match} (Actual: {actual_cmd})")
                
                inference_count += 1
                time.sleep(0.1) # Artificial slight delay just so you can actually read the terminal output
                
                if inference_count >= 20: 
                    break # Stop demo after 20 predictions

    print("\nReal-Time Simulation Complete. Engine Offline.")