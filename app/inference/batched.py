import torch
import time

class BatchedInference:
    def __init__(self):
        self.model = self.load_model()

    def load_model(self):
        model = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(28*28, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 10)
        )

        model.load_state_dict(torch.load("models/model.pth"))
        model.eval()
        return model

    def predict_batch(self, batch_size=8):
        # create batch input
        batch_input = torch.randn(batch_size, 1, 28, 28)

        start = time.time()

        with torch.no_grad():
            output = self.model(batch_input)

        latency = time.time() - start

        return output, latency