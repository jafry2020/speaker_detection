import os
import numpy as np
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten, BatchNormalization, Input
from tensorflow.keras.utils import to_categorical
import resampy

DATASET_PATH = "dataset"
MODEL_SAVE_PATH = "speaker_recognition_model.keras" # Use .keras format

# --- CONFIGURATION ---
MAX_DURATION = 3
SAMPLE_RATE = 22050
INPUT_LENGTH = SAMPLE_RATE * MAX_DURATION
N_MFCC = 40

def augment_audio(y, sr):
    """
    Generates variations of the audio to increase dataset size.
    """
    augmented_data = []

    # 1. Original
    augmented_data.append(y)

    # 2. Add Noise
    noise = np.random.randn(len(y)) * 0.005
    augmented_data.append(y + noise)

    # 3. Pitch Shift (Lower)
    try:
        y_pitch_lower = librosa.effects.pitch_shift(y, sr=sr, n_steps=-2)
        augmented_data.append(y_pitch_lower)
    except: pass

    # 4. Pitch Shift (Higher)
    try:
        y_pitch_higher = librosa.effects.pitch_shift(y, sr=sr, n_steps=2)
        augmented_data.append(y_pitch_higher)
    except: pass

    # 5. Speed Change (Faster)
    try:
        y_fast = librosa.effects.time_stretch(y, rate=1.2)
        # Resizing is tricky with time stretch, so we crop/pad later
        augmented_data.append(y_fast)
    except: pass

    return augmented_data

def extract_features(audio_data):
    """
    Extract features from raw audio array.
    """
    try:
        # Pad or Truncate to ensure consistent length
        if len(audio_data) > INPUT_LENGTH:
            audio_data = audio_data[:INPUT_LENGTH]
        else:
            audio_data = np.pad(audio_data, (0, max(0, INPUT_LENGTH - len(audio_data))), "constant")

        # Extract MFCCs
        mfccs = librosa.feature.mfcc(y=audio_data, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
        return mfccs.T  # Shape: (TimeSteps, N_MFCC)

    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

def load_data(dataset_path):
    features = []
    labels = []

    for folder in os.listdir(dataset_path):
        folder_path = os.path.join(dataset_path, folder)
        if os.path.isdir(folder_path):
            print(f"Processing speaker: {folder}")
            for filename in os.listdir(folder_path):
                file_path = os.path.join(folder_path, filename)
                if filename.endswith('.wav'):
                    # Load the file ONCE
                    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, res_type='kaiser_fast')

                    # Generate Augmentations (1 file becomes ~5 files)
                    variations = augment_audio(y, sr)

                    for audio_var in variations:
                        data = extract_features(audio_var)
                        if data is not None:
                            features.append(data)
                            labels.append(folder)

    return np.array(features), np.array(labels)

# --- MAIN EXECUTION ---

# 1. Load Augmented Dataset
print("Loading and Augmenting dataset...")
X, y = load_data(DATASET_PATH)

if len(X) == 0:
    print("No data found!")
    exit()

print(f"Original files: ~20. Augmented dataset size: {len(X)}")

# 2. Encode Labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)
y_categorical = to_categorical(y_encoded, num_classes=num_classes)

# 3. Split Data (Stratify ensures we get examples of both speakers in train and test)
X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42, stratify=y_encoded)

# 4. Build A "Tiny" CNN Model
# We reduce complexity because we have small data.
input_shape = (X_train.shape[1], X_train.shape[2])

model = Sequential([
    Input(shape=input_shape),

    # Smaller filter count (16 instead of 64) to prevent memorization
    Conv1D(16, kernel_size=3, activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    Dropout(0.3), # High dropout to force generalization

    Conv1D(32, kernel_size=3, activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    Dropout(0.3),

    Flatten(),

    Dense(32, activation='relu'),
    Dropout(0.4),

    Dense(num_classes, activation='softmax')
])

# 5. Compile
# Using a smaller learning rate helps small datasets converge smoothly
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)

model.compile(loss='categorical_crossentropy',
              optimizer=optimizer,
              metrics=['accuracy'])

# 6. Train
# Increased epochs because learning rate is lower
history = model.fit(X_train, y_train,
                    epochs=70,
                    batch_size=8, # Smaller batch size for small data
                    validation_data=(X_test, y_test),
                    verbose=1)

# 7. Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc*100:.2f}%")

model.save(MODEL_SAVE_PATH)
np.save("classes.npy", le.classes_)
