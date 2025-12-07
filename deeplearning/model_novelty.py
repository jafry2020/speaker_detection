import os
import numpy as np
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, BatchNormalization, Input, Layer, Multiply, GlobalAveragePooling1D, Concatenate, Activation
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import backend as K

DATASET_PATH = "dataset"
MODEL_SAVE_PATH = "attention_speaker_model.keras"

# --- CONFIGURATION ---
MAX_DURATION = 3
SAMPLE_RATE = 22050
INPUT_LENGTH = SAMPLE_RATE * MAX_DURATION
N_MFCC = 40

# --- NOVELTY: CUSTOM ATTENTION LAYER ---
class Attention(Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape):
        # Trainable weight parameters
        self.W = self.add_weight(name="att_weight", shape=(input_shape[-1], 1), initializer="normal")
        self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1), initializer="zeros")
        super(Attention, self).build(input_shape)

    def call(self, x):
        # Calculate attention scores (e)
        # We apply a tanh activation to the dot product of input and weights
        e = K.tanh(K.dot(x, self.W) + self.b)
        
        # Convert scores to probabilities (alphas) using Softmax
        a = K.softmax(e, axis=1)
        
        # Apply the weights to the original input (Weighted Sum)
        output = x * a
        
        # Sum over the time dimension to get the context vector
        return K.sum(output, axis=1)

def augment_audio(y, sr):
    """ Generates variations of the audio to increase dataset size. """
    augmented_data = []
    augmented_data.append(y) # Original

    # Noise
    noise = np.random.randn(len(y)) * 0.005
    augmented_data.append(y + noise)

    # Pitch Shift (Lower)
    try:
        y_pitch_lower = librosa.effects.pitch_shift(y, sr=sr, n_steps=-2)
        augmented_data.append(y_pitch_lower)
    except: pass

    # Pitch Shift (Higher)
    try:
        y_pitch_higher = librosa.effects.pitch_shift(y, sr=sr, n_steps=2)
        augmented_data.append(y_pitch_higher)
    except: pass

    # Speed Change
    try:
        y_fast = librosa.effects.time_stretch(y, rate=1.2)
        augmented_data.append(y_fast)
    except: pass

    return augmented_data

def extract_features(audio_data):
    try:
        if len(audio_data) > INPUT_LENGTH:
            audio_data = audio_data[:INPUT_LENGTH]
        else:
            audio_data = np.pad(audio_data, (0, max(0, INPUT_LENGTH - len(audio_data))), "constant")

        # Standard MFCC
        mfccs = librosa.feature.mfcc(y=audio_data, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
        
        # OPTIONAL NOVELTY 2: Feature Engineering (Adding Deltas)
        # Deltas capture the *velocity* of the change in speech
        # mfcc_delta = librosa.feature.delta(mfccs)
        # return np.concatenate((mfccs, mfcc_delta), axis=0).T 
        
        return mfccs.T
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
                    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, res_type='kaiser_fast')
                    variations = augment_audio(y, sr)
                    for audio_var in variations:
                        data = extract_features(audio_var)
                        if data is not None:
                            features.append(data)
                            labels.append(folder)
    return np.array(features), np.array(labels)

# --- EXECUTION ---
print("Loading and Augmenting dataset...")
X, y = load_data(DATASET_PATH)

if len(X) == 0:
    print("No data found!")
    exit()

le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)
y_categorical = to_categorical(y_encoded, num_classes=num_classes)

X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42, stratify=y_encoded)

# --- NOVEL MODEL ARCHITECTURE (Functional API) ---

# Input Layer
inputs = Input(shape=(X_train.shape[1], X_train.shape[2]))

# CNN Block 1
x = Conv1D(16, kernel_size=3, padding='same')(inputs)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = MaxPooling1D(pool_size=2)(x)
x = Dropout(0.3)(x)

# CNN Block 2
x = Conv1D(32, kernel_size=3, padding='same')(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = MaxPooling1D(pool_size=2)(x)
x = Dropout(0.3)(x)

# --- THE NOVELTY INSERTION ---
# Instead of Flatten(), we use our custom Attention Layer
# This calculates a weighted sum of the features based on their importance
attention_vector = Attention()(x)

# Dense Layers (Classifier)
x = Dense(32, activation='relu')(attention_vector)
x = Dropout(0.4)(x)
outputs = Dense(num_classes, activation='softmax')(x)

# Create Model
model = Model(inputs=inputs, outputs=outputs)

# Optimizer
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)

model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

model.summary()

# Train
history = model.fit(X_train, y_train,
                    epochs=70,
                    batch_size=8,
                    validation_data=(X_test, y_test),
                    verbose=1)

# Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy with Attention Mechanism: {test_acc*100:.2f}%")

model.save(MODEL_SAVE_PATH)
np.save("classes.npy", le.classes_)