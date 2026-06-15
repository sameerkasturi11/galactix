# ==========================================================
# JIOSAAVN BCI CONTROLLER (FINAL PRODUCTION BUILD)
# ==========================================================

import os
import sys
import pandas as pd
import numpy as np
import json
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

# 1. Load and Train ML Engine
file_path = "user_a.csv"
if not os.path.exists(file_path):
    sys.exit("🚨 CRITICAL ERROR: Dataset 'user_a.csv' not found!")

# Data Loading
df = pd.read_csv(file_path)
df = df.drop_duplicates()
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

X = df.drop("Class", axis=1)
y = df["Class"].astype(int)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 2. Pipeline Configuration
pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy="mean")),
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=0.95)),
    ('svm', CalibratedClassifierCV(SVC(kernel="rbf", C=5), ensemble=False))
])
pipeline.fit(X_train, y_train)

# 3. Logic Mapping (3 Classes -> 3 Commands)
def get_jiosaavn_action(state):
    mapping = {
        "REST": "PLAY / PAUSE", 
        "LEFT_HAND": "NEXT TRACK", 
        "RIGHT_HAND": "PREVIOUS TRACK"
    }
    return mapping.get(state, "NONE")

# 4. Processing 30 Random Samples
json_results = []
random_indices = np.random.choice(len(X_test), 30, replace=False)

for idx in random_indices:
    row = X_test.iloc[[idx]]
    prob = pipeline.predict_proba(row)[0]
    pred_idx = np.argmax(prob)
    max_prob = np.max(prob)
    
    # State mapping
    state_names = ["REST", "LEFT_HAND", "RIGHT_HAND"]
    state = state_names[pred_idx] if max_prob >= 0.70 else "REST"
    command = get_jiosaavn_action(state)
    
    # Create dictionary entry
    entry = {
        "sample_id": int(idx),
        "brain_state": state,
        "confidence": round(float(max_prob), 4),
        "jiosaavn_action": command
    }
    json_results.append(entry)

# 5. Save results to a file in the current directory
output_file = "bci_results.json"
with open(output_file, "w") as f:
    json.dump(json_results, f, indent=4)

print(f"✅ Success! 30 samples processed.")
print(f"✅ JSON output saved to: {os.path.join(os.getcwd(), output_file)}")

# Display the output for verification
print(json.dumps(json_results, indent=4))