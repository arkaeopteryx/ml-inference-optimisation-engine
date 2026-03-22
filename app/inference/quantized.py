import torch
import time

class QuantizedInference:
    def __init__(self):
        self.model = self.load_model()

    def load_model(self):
        model = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(28*28, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 10)
        )

        # Apply quantization
        model = torch.quantization.quantize_dynamic(
            model,
            {torch.nn.Linear},
            dtype=torch.qint8
        )

        model.load_state_dict(torch.load("models/quantized_model.pth"))
        model.eval()
        return model

    def predict(self, input_tensor):
        start = time.time()

        with torch.no_grad():
            output = self.model(input_tensor)

        latency = time.time() - start
        return output, latency