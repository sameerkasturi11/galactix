"""
================================================================================
🧠 PROJECT SYNAPTIMESH: TASK 3 (BCI WEB CONTROLLER)
================================================================================

Strict 1-to-1 Mapping (Demo Ready):
- REST (State 0)       -> PLAY / PAUSE
- LEFT HAND (State 1)  -> PREVIOUS TRACK
- RIGHT HAND (State 2) -> NEXT TRACK

Includes "State Lock" to prevent the same command from spamming consecutively.
================================================================================
"""

import pandas as pd
import numpy as np
import json
import os
import time
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- SELENIUM WEBDRIVER IMPORTS ---
from selenium import webdriver
from selenium.webdriver.chrome.options import Options

# --- 1. ML PIPELINE & ANALYTICS ---
print("⚙️ Training Machine Learning Pipeline...")
df = pd.read_csv("user_a.csv").drop_duplicates()
X = df.drop("Class", axis=1)
y = df["Class"].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy="mean")),
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=0.95)),
    ('svm', CalibratedClassifierCV(SVC(kernel="rbf", C=5), ensemble=False))
])
pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)
print(f"✅ Model Accuracy: {accuracy_score(y_test, preds) * 100:.2f}%\n")

# --- 2. INITIALIZE JIOSAAVN WEB CONNECTION ---
print("🌐 Launching JioSaavn Website Connection...")
chrome_options = Options()
chrome_options.add_experimental_option("detach", True) 
driver = webdriver.Chrome(options=chrome_options)
driver.get("https://www.jiosaavn.com/")

print("⏳ ACTION REQUIRED:")
print("1. Please quickly search for a song and hit PLAY manually.")
print("2. You have 20 seconds before the BCI takes over...")
time.sleep(20)

# --- 3. WEB DOM CONTROL LOGIC ---
def send_web_command(command):
    try:
        if command == 'playpause':
            driver.execute_script("""
                var pauseBtn = document.querySelector('button[title="Pause"], button[aria-label="Pause"]');
                var playBtn = document.querySelector('button[title="Play"], button[aria-label="Play"]');
                if (pauseBtn && pauseBtn.offsetHeight > 0) pauseBtn.click();
                else if (playBtn && playBtn.offsetHeight > 0) playBtn.click();
            """)
        elif command == 'nexttrack':
            driver.execute_script("var a = document.querySelector('audio'); if(a && a.duration) a.currentTime = a.duration - 0.5;")
        elif command == 'prevtrack':
            driver.execute_script("var a = document.querySelector('audio'); if(a) a.currentTime = 0;")
    except Exception:
        pass

# --- 4. STRICT 1-TO-1 MAPPING ---
format_mapping = {0: "REST", 1: "LEFT_HAND", 2: "RIGHT_HAND"}
ACTION_MAP = {
    0: ('playpause', "PLAY / PAUSE"),
    1: ('prevtrack', "PREVIOUS TRACK"),
    2: ('nexttrack', "NEXT TRACK")
}

# --- 5. EXECUTION & LOGGING ---
print("\n🧠 BCI Web Controller Active! Injecting Commands...\n")

json_results = []
last_action_time = 0
last_triggered_state = None # The "State Lock" variable
COOLDOWN = 3.0 

for i in range(len(X_test)):
    sample = X_test.iloc[[i]]
    probs = pipeline.predict_proba(sample)[0]
    max_prob = np.max(probs)
    pred = int(np.argmax(probs))
    
    # Require 80% confidence for maximum reliability
    if max_prob >= 0.80:
        
        # STATE LOCK: Only fire if it's a NEW brain state (prevents spamming)
        if pred != last_triggered_state:
            current_time = time.time()
            
            # Enforce 3-second cooldown
            if current_time - last_action_time >= COOLDOWN:
                cmd_id, action_text = ACTION_MAP[pred]
                
                send_web_command(cmd_id)
                
                # Update locks
                last_action_time = current_time
                last_triggered_state = pred 
                
                # EXACT JSON formatting requested
                entry = {
                    "sample_id": int(i),
                    "brain_state": format_mapping[pred],
                    "confidence": round(float(max_prob), 4),
                    "jiosaavn_action": action_text
                }
                
                json_results.append(entry)
                print(json.dumps(entry, indent=2))

    time.sleep(1.0) 

with open("bci_results.json", "w") as f:
    json.dump(json_results, f, indent=4)

print(f"\n✅ Execution complete. Log saved to: {os.path.abspath('bci_results.json')}")