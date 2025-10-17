
import pandas as pd
import numpy as np
import os

# --- Configuration ---
BASE_DIR = r'C:\Users\14180\Semiconductor yield prediction and root cause analysis platform\secom'
DATA_PATH = os.path.join(BASE_DIR, 'secom.data')
LABELS_PATH = os.path.join(BASE_DIR, 'secom_labels.data')
OUTPUT_PATH = os.path.join(BASE_DIR, 'secom_cleaned.csv')
MISSING_THRESHOLD = 0.5 # Threshold to remove columns with more than 50% missing values

# --- Data Loading and Merging ---
print("Step 1: Loading and merging data...")
col_names = [f'sensor_{i}' for i in range(590)]
features_df = pd.read_csv(DATA_PATH, sep=' ', header=None, names=col_names)
labels_df = pd.read_csv(LABELS_PATH, sep=' ', header=None, names=['label', 'timestamp'])
secom_df = pd.concat([features_df, labels_df], axis=1)
secom_df['label'] = secom_df['label'].replace({-1: 0, 1: 1})
print(f"Initial shape: {secom_df.shape}")

# --- Data Cleaning ---
# 1. Remove columns with high percentage of missing values
print(f"\nStep 2: Removing columns with more than {MISSING_THRESHOLD:.0%} missing values...")
missing_fractions = secom_df.isnull().sum() / len(secom_df)
columns_to_drop = missing_fractions[missing_fractions > MISSING_THRESHOLD].index
secom_df.drop(columns=columns_to_drop, inplace=True)
print(f"Dropped {len(columns_to_drop)} columns. New shape: {secom_df.shape}")

# 2. Impute remaining missing values with the median
print("\nStep 3: Imputing remaining missing values with column medians...")
# We calculate medians *before* splitting to avoid data leakage, which is acceptable for imputation.
# However, for a more rigorous approach, one would fit the imputer on the training set only.
# For this project, overall median is a reasonable simplification.
for col in secom_df.columns:
    if secom_df[col].isnull().any():
        median_val = secom_df[col].median()
        secom_df[col].fillna(median_val, inplace=True)
print("Imputation complete. No more missing values.")

# 3. Remove zero-variance features
print("\nStep 4: Removing zero-variance features (columns with a single unique value)...")
# We need to exclude non-sensor columns from this check
non_sensor_cols = ['label', 'timestamp']
sensor_cols = [col for col in secom_df.columns if col not in non_sensor_cols]
variance = secom_df[sensor_cols].var()
zero_variance_cols = variance[variance == 0].index
secom_df.drop(columns=zero_variance_cols, inplace=True)
print(f"Dropped {len(zero_variance_cols)} zero-variance columns. Final shape: {secom_df.shape}")

# --- Save Cleaned Data ---
print(f"\nStep 5: Saving cleaned data to {OUTPUT_PATH}...")
secom_df.to_csv(OUTPUT_PATH, index=False)

print("\nData cleaning process complete!")
