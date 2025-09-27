import os
import librosa
import numpy as np


# Mapping of RAVDESS emotion codes to emotion labels

EMOTION_MAP = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}


# Function to load RAVDESS dataset

def load_ravdess(dataset_path='data/RAVDESS/audio_speech_actors_01-24'):
    """
    Load audio files from the RAVDESS Emotional Speech Dataset.
    
    Steps:
    1. Iterate through actor folders (Actor_01, Actor_02, ...).
    2. Load each .wav audio file at 16kHz and mono channel.
    3. Trim leading/trailing silences using librosa.effects.trim().
    4. Normalize audio amplitude to range [-1,1].
    5. Extract the emotion code from the filename and convert to integer label.
    
    Returns:
    - data: list of 1D numpy arrays (audio signals)
    - labels: list of integer labels corresponding to emotions
    """
    data = []
    labels = []

    # Loop through each actor folder
    for actor_folder in os.listdir(dataset_path):
        actor_path = os.path.join(dataset_path, actor_folder)

        # Ensure it is a directory
        if not os.path.isdir(actor_path):
            continue

        # Loop through all .wav files in actor folder
        for file in os.listdir(actor_path):
            if file.endswith(".wav"):
                file_path = os.path.join(actor_path, file)
                
                # Load audio with 16kHz sampling rate, mono channel
                audio, sr = librosa.load(file_path, sr=16000, mono=True)
                
                # Trim leading and trailing silence
                audio, _ = librosa.effects.trim(audio)
                
                # Normalize audio to standard amplitude range
                audio = librosa.util.normalize(audio)
                
                # Append audio to data list
                data.append(audio)
                
                # Extract emotion code from filename (e.g., '03' for happy)
                emotion_code = file.split('-')[2]
                
                # Convert emotion code to integer label and append
                labels.append(int(emotion_code))
    
    return data, labels
