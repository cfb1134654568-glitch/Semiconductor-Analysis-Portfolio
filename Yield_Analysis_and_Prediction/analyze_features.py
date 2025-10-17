import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import joblib # For saving the model

# --- Configuration ---
BASE_DIR = r'C:\Users\14180\Semiconductor yield prediction and root cause analysis platform\secom'
CLEANED_DATA_PATH = os.path.join(BASE_DIR, 'secom_cleaned.csv')
OUTPUT_CHART_PATH = os.path.join(BASE_DIR, 'feature_importance.png')
MODEL_PATH = os.path.join(BASE_DIR, 'yield_prediction_model.joblib') # Path to save the model

# --- Load Data ---
print("Step 1: Loading cleaned data...")
df = pd.read_csv(CLEANED_DATA_PATH)

# --- Prepare Data for Modeling ---
print("Step 2: Preparing data for modeling...")
X = df.drop(columns=['label', 'timestamp'])
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# --- Handle Class Imbalance with SMOTE ---
print("Step 3: Applying SMOTE to handle class imbalance...")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# --- Train RandomForest Model ---
print("\nStep 4: Training RandomForest model...")
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
rf_classifier.fit(X_train_resampled, y_train_resampled)

# --- Save the trained model ---
print(f"Step 5: Saving trained model to {MODEL_PATH}...")
joblib.dump(rf_classifier, MODEL_PATH)

# --- Extract, Visualize, and Save Feature Importances ---
print("Step 6: Extracting and visualizing top 20 feature importances...")
importances = rf_classifier.feature_importances_
feature_names = X.columns

feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)

top_20_features = feature_importance_df.head(20)

# Save the feature importance chart
plt.figure(figsize=(12, 8))
plt.barh(top_20_features['feature'], top_20_features['importance'])
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.title('Top 20 Most Important Features for Predicting Failure')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(OUTPUT_CHART_PATH)
print(f"\nFeature importance chart saved to: {OUTPUT_CHART_PATH}")

print("\nAnalysis and model training complete!")