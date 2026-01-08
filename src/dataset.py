import torch
from torch.utils.data import Dataset

class EEGDenoiseDataset(Dataset):
    def __init__(self, clean_segments):
        self.clean = torch.tensor(clean_segments, dtype=torch.float32)
        self.noisy = self.clean + 0.1 * torch.randn_like(self.clean)

    def __len__(self):
        return len(self.clean)

    def __getitem__(self, idx):
        return self.noisy[idx], self.clean[idx]
