import mne
import numpy as np

def load_edf(file_path):
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    data = raw.get_data()       # shape: (64, time)
    sfreq = raw.info["sfreq"]   # should be 160 Hz
    return data, sfreq


def segment_eeg(data, sfreq, window_sec=2.0, overlap=0.5):
    window_size = int(window_sec * sfreq)
    step = int(window_size * (1 - overlap))

    segments = []
    for start in range(0, data.shape[1] - window_size, step):
        segment = data[:, start:start + window_size]
        segments.append(segment)

    return np.array(segments)  # (N, 64, T)

def add_noise(clean_eeg, noise_std=0.1):
    noise = noise_std * np.random.randn(*clean_eeg.shape)
    return clean_eeg + noise

