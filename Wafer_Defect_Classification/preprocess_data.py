import pandas as pd
import numpy as np
import os
import gc
from skimage.transform import resize
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def preprocess_and_save():
    base_dir = r'C:\Users\14180\Intelligent classification of wafer defects'
    file_path = os.path.join(base_dir, 'LSWMD.pkl')
    output_filepath = os.path.join(base_dir, 'processed_data.npz')
    
    IMG_SIZE = 32
    MAX_SAMPLES_PER_CLASS = 2000

    df = pd.read_pickle(file_path)

    def get_label(label_array):
        if hasattr(label_array, 'size') and label_array.size > 0:
            return label_array[0][0]
        return 'none'

    df['set_type'] = df['trianTestLabel'].apply(get_label)
    df['defect_type'] = df['failureType'].apply(get_label)

    training_df = df[df['set_type'] == 'Training'].copy()
    training_df = training_df[training_df['defect_type'] != 'none']

    balanced_df = training_df.groupby('defect_type').apply(
        lambda x: x.sample(min(len(x), MAX_SAMPLES_PER_CLASS), random_state=42)
    ).reset_index(drop=True)
    
    print("Cleaned and balanced dataset distribution:")
    print(balanced_df['defect_type'].value_counts())

    del df, training_df
    gc.collect()

    X = []
    y = []

    for i, row in balanced_df.iterrows():
        wafer_map = row['waferMap']
        resized_map = resize(wafer_map, (IMG_SIZE, IMG_SIZE), anti_aliasing=True)
        X.append(resized_map / 2.0)
        y.append(row['defect_type'])

    X = np.array(X).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    y = np.array(y)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    
    train_X, val_X, train_y, val_y = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    np.savez_compressed(
        output_filepath, 
        train_X=train_X, 
        train_y=train_y, 
        val_X=val_X, 
        val_y=val_y,
        encoder_classes=encoder.classes_
    )
    print(f"Successfully saved processed data to {output_filepath}")

if __name__ == "__main__":
    preprocess_and_save()