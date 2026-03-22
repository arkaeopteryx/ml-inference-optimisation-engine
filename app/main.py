#main inference module 
from fastapi import FastAPI
import torch
from app.inference.engine import InferenceEngine
from app.utils.benchmark import log_latency, get_stats
from app.inference.quantized import QuantizedInference
from app.inference.batched import BatchedInference
app = FastAPI()
baseline_engine = InferenceEngine()
quant_engine = QuantizedInference()
engine = InferenceEngine()
batched_engine = BatchedInference()

@app.get("/")
def home():
    return {"message": "ML Inference Engine Running"}
@app.post("/predict")
def predict(mode: str = "baseline"):
    
    if mode == "batched":
        output, latency = batched_engine.predict_batch()
        return {
            "mode": "batched",
            "batch_size": len(output),
            "latency": latency
        }

    dummy_input = torch.randn(1, 1, 28, 28)

    if mode == "quantized":
        output, latency = quant_engine.predict(dummy_input)
    else:
        output, latency = baseline_engine.predict(dummy_input)

    log_latency(mode, latency)

    return {
        "mode": mode,
        "prediction": output.argmax().item(),
        "latency": latency
    }
@app.get("/stats")
def stats():
    return get_stats()