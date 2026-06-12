import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Functional Mapping
COMMAND_MAP = {
    0.0: "STASIS",
    1.0: "VECTOR_NEGATIVE",
    2.0: "VECTOR_POSITIVE"
}

def run_production_pipeline(filepath):
    df = pd.read_csv(filepath)
    X = df.drop(columns=['Class'])
    y = df['Class']

    # Strict Holdout Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Model Selection Pipeline
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "SVM (RBF)": SVC(kernel='rbf', random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
    }
    
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}
    
    for name, model in models.items():
        pipeline = Pipeline([('scaler', StandardScaler()), ('classifier', model)])
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv_strategy, scoring='accuracy', n_jobs=-1)
        cv_results[name] = round(float(np.mean(scores)), 4)

    best_model_name = max(cv_results, key=cv_results.get)
    
    # Final Pipeline Training
    final_pipeline = Pipeline([('scaler', StandardScaler()), ('classifier', models[best_model_name])])
    final_pipeline.fit(X_train, y_train)
    y_pred = final_pipeline.predict(X_test)
    
    # Generate Performance Report
    report = classification_report(y_test, y_pred, output_dict=True)
    
    # Feature Importance (Surrogate)
    rf_surrogate = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
    top_features = [{"feature": X.columns[i], "score": round(float(rf_surrogate.feature_importances_[i]), 4)} 
                    for i in np.argsort(rf_surrogate.feature_importances_)[::-1][:10]]

    # Final Output
    final_data = {
        "best_model": best_model_name,
        "cv_accuracy": cv_results,
        "command_mapping": COMMAND_MAP,
        "metrics": report,
        "top_features": top_features
    }
    
    with open("bci_final_production.json", "w") as f:
        json.dump(final_data, f, indent=4)
        
    print(f"✅ Production Pipeline Complete. Best model: {best_model_name}")
    print("Results saved to 'bci_final_production.json'")

if __name__ == "__main__":
    run_production_pipeline('user_a.csv')