import torch
from torch.utils.data import DataLoader

from preprocessing import load_edf, segment_eeg
from dataset import EEGDenoiseDataset
from models.vanilla_transformer import VanillaEEGTransformer

edf_path = "data/raw/S001R03.edf"

data, sfreq = load_edf(edf_path)
segments = segment_eeg(data, sfreq)

dataset = EEGDenoiseDataset(segments)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = VanillaEEGTransformer().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = torch.nn.MSELoss()

epochs = 20

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for noisy, clean in loader:
        noisy = noisy.to(device)
        clean = clean.to(device)

        optimizer.zero_grad()
        output = model(noisy)
        loss = loss_fn(output, clean)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.6f}")

