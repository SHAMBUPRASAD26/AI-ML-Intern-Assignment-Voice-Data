#imports
import streamlit as st
import librosa
import numpy as np
import tensorflow as tf


# Emotion Mapping (0-based)

emotion_map = {
    0: "neutral",
    1: "calm",
    2: "happy",
    3: "sad",
    4: "angry",
    5: "fearful",
    6: "disgust",
    7: "surprised"
}


# Load trained CNN model

@st.cache(allow_output_mutation=True)
def load_model():
    return tf.keras.models.load_model('cnn_model.h5')

cnn_model = load_model()


# Streamlit UI

st.title("🎤 Voice Emotion Recognition")
uploaded_file = st.file_uploader("Upload a voice clip (.wav)", type=["wav"])

if uploaded_file:
    st.audio(uploaded_file, format="audio/wav")  # play uploaded audio
    
    with st.spinner("Processing audio..."):
        # Load audio
        audio, sr = librosa.load(uploaded_file, sr=16000, mono=True)
        
        # Trim silences and normalize
        audio, _ = librosa.effects.trim(audio)
        audio = librosa.util.normalize(audio)
        
        # Extract Mel-spectrogram
        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        
        # Pad/Truncate to 128 time frames
        max_len = 128
        if mel_db.shape[1] < max_len:
            mel_db = np.pad(mel_db, ((0,0),(0,max_len - mel_db.shape[1])), mode='constant')
        else:
            mel_db = mel_db[:, :max_len]
        
        # Add batch and channel dimensions for CNN
        mel_input = mel_db[np.newaxis, ..., np.newaxis]
        
        # Predict emotion
        pred_prob = cnn_model.predict(mel_input)
        pred_index = np.argmax(pred_prob)
        pred_emotion = emotion_map[pred_index]
        
        # Display result
        st.success(f"Predicted Emotion: **{pred_emotion}**")
        st.bar_chart(pred_prob[0], use_container_width=True)  # optional: show probabilities
