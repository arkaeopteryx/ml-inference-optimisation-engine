import torch
import torch.nn as nn
import os

print("Starting quantization...")

# Model architecture
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28*28, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

# Load trained model
model.load_state_dict(torch.load("models/model.pth"))
model.eval()

print("Model loaded")

# Apply quantization
quantized_model = torch.quantization.quantize_dynamic(
    model,
    {nn.Linear},
    dtype=torch.qint8
)

print("Quantization done")

# 🔥 SAFE PATH (no bugs)
save_path = os.path.join("models", "quantized_model.pth")

# Save
torch.save(quantized_model.state_dict(), save_path)

print("Saved at:", save_path)