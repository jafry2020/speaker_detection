import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
from tensorflow.keras import backend as K

# --- CONFIGURATION ---
MODEL_PATH = "attention_speaker_model.keras"
CLASSES_PATH = "classes.npy"
MAX_DURATION = 3
SAMPLE_RATE = 22050
INPUT_LENGTH = SAMPLE_RATE * MAX_DURATION
N_MFCC = 40

# --- CRITICAL: REDEFINE CUSTOM LAYER ---
# Keras needs this class definition to know how to reconstruct the layer
class Attention(Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name="att_weight", shape=(input_shape[-1], 1), initializer="normal")
        self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1), initializer="zeros")
        super(Attention, self).build(input_shape)

    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        output = x * a
        return K.sum(output, axis=1)

def prepare_input(file_path):
    """
    Loads and processes an audio file exactly like the training phase.
    """
    try:
        # 1. Load audio
        audio, _ = librosa.load(file_path, sr=SAMPLE_RATE, res_type='kaiser_fast')

        # 2. Pad or Truncate (Must be exactly 3 seconds)
        if len(audio) > INPUT_LENGTH:
            audio = audio[:INPUT_LENGTH]
        else:
            audio = np.pad(audio, (0, max(0, INPUT_LENGTH - len(audio))), "constant")

        # 3. Extract MFCCs
        mfccs = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)

        # 4. Transpose to (TimeSteps, N_MFCC)
        mfccs = mfccs.T

        # 5. Add Batch Dimension: (1, TimeSteps, N_MFCC) for the model
        return np.expand_dims(mfccs, axis=0)

    except Exception as e:
        print(f"Error processing file: {e}")
        return None

def predict_speaker(file_path):
    # 1. Load Model with Custom Objects
    print("Loading model...")
    try:
        # We must tell Keras to map the string 'Attention' to our class Attention
        model = load_model(MODEL_PATH, custom_objects={'Attention': Attention})
        classes = np.load(CLASSES_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 2. Prepare Audio
    print(f"Processing audio: {file_path}")
    input_data = prepare_input(file_path)

    if input_data is None:
        return

    # 3. Predict
    prediction = model.predict(input_data)

    # 4. Decode Result
    predicted_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    predicted_speaker = classes[predicted_index]

    print(f"\n--------------------------------")
    print(f"Predicted Speaker: {predicted_speaker.upper()}")
    print(f"Confidence:        {confidence:.2f}%")
    print(f"--------------------------------")

# --- TEST IT ---
# Replace this with your actual test file path
test_file = "dataset/ilsa/ilsa1.wav"

predict_speaker(test_file)