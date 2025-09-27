import librosa
import numpy as np


# Extract MFCC features

def extract_mfccs(data, n_mfcc=40, max_len=128):
    """
    Extract MFCC (Mel-Frequency Cepstral Coefficients) features from audio data.
    
    Parameters:
    - data: list of 1D numpy arrays (audio signals)
    - n_mfcc: number of MFCC coefficients to extract
    - max_len: fixed number of time frames for padding/truncation
    
    Returns:
    - 2D numpy array of shape (num_samples, n_mfcc*max_len)
      suitable for classical ML models (Random Forest, Logistic Regression)
    """
    features = []
    for d in data:
        # Compute MFCC
        mfcc = librosa.feature.mfcc(y=d, sr=16000, n_mfcc=n_mfcc)
        mfcc = mfcc.T  # shape: (time_frames, n_mfcc)

        # Pad with zeros if shorter than max_len
        if mfcc.shape[0] < max_len:
            pad_rows = max_len - mfcc.shape[0]
            mfcc = np.pad(mfcc, ((0, pad_rows), (0,0)), mode='constant')
        # Truncate if longer than max_len
        else:
            mfcc = mfcc[:max_len, :]
        
        # Flatten 2D MFCC to 1D array for classical ML
        features.append(mfcc.flatten())
    
    return np.array(features)



# Extract Mel-spectrograms

def extract_melspectrograms(data, n_mels=128, max_len=128):
    """
    Extract Mel-spectrogram features from audio data.
    
    Parameters:
    - data: list of 1D numpy arrays (audio signals)
    - n_mels: number of Mel bands
    - max_len: fixed number of time frames for padding/truncation
    
    Returns:
    - 4D numpy array of shape (num_samples, n_mels, max_len, 1)
      suitable as input for CNN models
    """
    mel_specs = []
    for d in data:
        # Compute Mel-spectrogram
        mel = librosa.feature.melspectrogram(y=d, sr=16000, n_mels=n_mels)
        mel_db = librosa.power_to_db(mel, ref=np.max)  # Convert to dB scale

        # Pad with zeros if shorter than max_len
        if mel_db.shape[1] < max_len:
            mel_db = np.pad(mel_db, ((0,0),(0,max_len - mel_db.shape[1])), mode='constant')
        # Truncate if longer than max_len
        else:
            mel_db = mel_db[:, :max_len]
        
        mel_specs.append(mel_db)
    
    # Add channel dimension for CNN input
    return np.array(mel_specs)[..., np.newaxis]


# Extract Chroma features

def extract_chroma(data, n_chroma=12, max_len=128):
    """
    Extract Chroma features from audio data.
    
    Parameters:
    - data: list of 1D numpy arrays (audio signals)
    - n_chroma: number of chroma bins (typically 12)
    - max_len: fixed number of time frames for padding/truncation
    
    Returns:
    - 2D numpy array of shape (num_samples, n_chroma*max_len)
      suitable for classical ML models
    """
    features = []
    for d in data:
        # Compute Chroma STFT
        chroma = librosa.feature.chroma_stft(y=d, sr=16000, n_chroma=n_chroma)

        # Pad with zeros if shorter than max_len
        if chroma.shape[1] < max_len:
            chroma = np.pad(chroma, ((0,0),(0,max_len - chroma.shape[1])), mode='constant')
        # Truncate if longer than max_len
        else:
            chroma = chroma[:, :max_len]
        
        # Flatten to 1D array for classical ML
        features.append(chroma.flatten())
    
    return np.array(features)
