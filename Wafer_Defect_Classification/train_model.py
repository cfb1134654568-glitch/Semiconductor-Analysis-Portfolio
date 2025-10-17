
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

def train_model():
    base_dir = r'C:\Users\14180\Intelligent classification of wafer defects'
    data_path = os.path.join(base_dir, 'processed_data.npz')
    
    EPOCHS = 20
    BATCH_SIZE = 32

    try:
        data = np.load(data_path)
        train_X, train_y = data['train_X'], data['train_y']
        val_X, val_y = data['val_X'], data['val_y']
    except FileNotFoundError:
        print(f"Error: Data file not found at {data_path}. Please run preprocess_data.py first.")
        return

    input_shape = train_X.shape[1:]
    num_classes = len(np.unique(train_y))

    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        train_X, train_y,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(val_X, val_y),
        verbose=2
    )

    model_path = os.path.join(base_dir, 'wafer_defect_model.h5')
    model.save(model_path)
    print(f"Successfully trained and saved model to {model_path}")

if __name__ == '__main__':
    train_model()
