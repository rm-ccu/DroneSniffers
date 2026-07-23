import librosa
import numpy as np
from pathlib import Path
from typing import Tuple


def extract_features_from_signal(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Extract a fixed-length feature vector from an audio signal.
    """
    # Ensure mono
    if y.ndim > 1:
        y = librosa.to_mono(y)

    # Optional: normalize volume
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))

    # STFT / frame parameters
    n_fft = 2048
    hop_length = 512

    # MFCCs
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=20, n_fft=n_fft, hop_length=hop_length
    )  # (20, T)

    # Delta MFCCs
    mfcc_delta = librosa.feature.delta(mfcc)

    # Spectral features
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop_length)[0]
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]

    # Aggregate over time: mean + std for each feature dimension
    feat_vec = np.hstack([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        mfcc_delta.mean(axis=1), mfcc_delta.std(axis=1),
        [centroid.mean(), centroid.std()],
        [bandwidth.mean(), bandwidth.std()],
        [rolloff.mean(), rolloff.std()],
        [zcr.mean(), zcr.std()],
        [rms.mean(), rms.std()],
    ])

    return feat_vec.astype(np.float32)


def extract_features_from_file(path: Path, target_sr: int = None) -> Tuple[np.ndarray, int]:
    """
    Load an audio file and extract its features.
    """
    y, sr = librosa.load(path, sr=target_sr)  # sr=None to keep original, or set fixed sr
    features = extract_features_from_signal(y, sr)
    return features, sr
