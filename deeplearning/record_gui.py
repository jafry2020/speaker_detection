import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
from tensorflow.keras import backend as K

import customtkinter as ctk
from tkinter import filedialog, messagebox

import sounddevice as sd
from scipy.io.wavfile import write
import tempfile
import os

# --- CONFIGURATION ---
MODEL_PATH = "attention_speaker_model.keras"
CLASSES_PATH = "classes.npy"
MAX_DURATION = 3
SAMPLE_RATE = 22050
INPUT_LENGTH = SAMPLE_RATE * MAX_DURATION
N_MFCC = 40
RECORD_SECONDS = 3  # length of recording window


# --- CUSTOM LAYER ---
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


# --- LOAD MODEL ONCE ---
try:
    model = load_model(MODEL_PATH, custom_objects={'Attention': Attention})
    classes = np.load(CLASSES_PATH)
except Exception as e:
    print("ERROR loading model:", e)
    raise SystemExit


# --- DATA PREP ---
def prepare_input(file_path):
    try:
        audio, _ = librosa.load(file_path, sr=SAMPLE_RATE, res_type='kaiser_fast')

        if len(audio) > INPUT_LENGTH:
            audio = audio[:INPUT_LENGTH]
        else:
            audio = np.pad(audio, (0, max(0, INPUT_LENGTH - len(audio))), "constant")

        mfccs = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
        mfccs = mfccs.T

        return np.expand_dims(mfccs, axis=0)

    except Exception:
        return None


# --- PREDICT ---
def predict_speaker(file_path):
    data = prepare_input(file_path)
    if data is None:
        return None, None

    prediction = model.predict(data)
    idx = np.argmax(prediction)
    confidence = float(np.max(prediction) * 100)
    speaker = classes[idx]

    return speaker, confidence


# --- GUI APP ---
class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Speaker Identification")
        self.geometry("600x450")

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.frame = ctk.CTkFrame(self, corner_radius=20)
        self.frame.pack(pady=20, padx=20, fill="both", expand=True)

        self.heading = ctk.CTkLabel(
            self.frame,
            text="Speaker Identification System",
            font=("Arial", 22, "bold")
        )
        self.heading.pack(pady=(15, 5))

        self.file_label = ctk.CTkLabel(
            self.frame,
            text="No file selected",
            text_color="gray",
            font=("Arial", 12)
        )
        self.file_label.pack(pady=(10, 2))

        # browse btn
        self.btn_browse = ctk.CTkButton(
            self.frame,
            text="Browse Audio",
            command=self.browse_file,
            height=40,
            width=200
        )
        self.btn_browse.pack(pady=8)

        # RECORD BUTTON
        self.btn_record = ctk.CTkButton(
            self.frame,
            text="🎙 Record Audio (3 sec)",
            command=self.record_audio,
            height=40,
            width=240,
            fg_color="#ff6f61",
            hover_color="#ff3b2f"
        )
        self.btn_record.pack(pady=8)

        # predict button
        self.btn_predict = ctk.CTkButton(
            self.frame,
            text="Predict Speaker",
            command=self.run_prediction,
            height=40,
            width=200,
            state="disabled"
        )
        self.btn_predict.pack(pady=8)

        # result labels
        self.result_label = ctk.CTkLabel(
            self.frame,
            text="",
            font=("Arial", 18, "bold")
        )
        self.result_label.pack(pady=(20, 5))

        self.conf_label = ctk.CTkLabel(
            self.frame,
            text="",
            font=("Arial", 14)
        )
        self.conf_label.pack()

        # status
        self.status_label = ctk.CTkLabel(
            self.frame,
            text="",
            font=("Arial", 12),
            text_color="lightgray"
        )
        self.status_label.pack(pady=(10, 5))

        self.file_path = None


    # --- File browse handler ---
    def browse_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3 *.ogg *.m4a *.flac")])
        if file_path:
            self.file_path = file_path
            self.file_label.configure(text=file_path, text_color="white")
            self.btn_predict.configure(state="normal")


    # --- Record audio from mic ---
    def record_audio(self):
        self.status_label.configure(text="Recording...", text_color="yellow")
        self.update()

        recording = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype=np.float32)
        sd.wait()  # block until finished

        # Save temp wav file
        tmp_file = os.path.join(tempfile.gettempdir(), "temp_record.wav")
        write(tmp_file, SAMPLE_RATE, recording)

        self.file_path = tmp_file
        self.file_label.configure(text="Microphone recording", text_color="white")
        self.btn_predict.configure(state="normal")

        self.status_label.configure(text="Recording complete", text_color="green")


    # --- Run prediction ---
    def run_prediction(self):
        if not self.file_path:
            messagebox.showwarning("Warning", "No audio file selected.")
            return

        self.status_label.configure(text="Processing...", text_color="yellow")
        self.update()

        speaker, confidence = predict_speaker(self.file_path)

        if speaker is None:
            self.status_label.configure(text="Error processing file", text_color="red")
            return

        if int(confidence) > 90:
            self.result_label.configure(text=f"Speaker: {speaker.upper()}", text_color="cyan")
            self.conf_label.configure(text=f"Confidence: {confidence:.2f}%")
            self.status_label.configure(text="Done!", text_color="green")
        else:
            self.result_label.configure(text=f"Speaker: Unknown", text_color="cyan")
            self.conf_label.configure(text=f"0%")
            self.status_label.configure(text="Done!", text_color="red")


# --- MAIN ---
if __name__ == "__main__":
    app = App()
    app.mainloop()
