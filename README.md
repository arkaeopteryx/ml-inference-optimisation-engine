# ML Inference Optimization Engine

A systems-focused machine learning project designed to analyze and optimize inference performance using multiple strategies such as quantization and batching.

---

## Overview

This project implements a modular ML inference pipeline and evaluates how different optimization techniques impact latency and throughput in real-time systems.

Unlike traditional ML projects that focus solely on accuracy, this work emphasizes **system performance, scalability, and deployment considerations**.

---

## System Architecture

```
Client Request
      ↓
 FastAPI Server
      ↓
Inference Engine (Mode Selector)
      ↓
---------------------------------------
|  Baseline Model                    |
|  Quantized Model (int8)           |
|  Batched Inference (parallel)     |
---------------------------------------
      ↓
Prediction + Latency Metrics
```

---

## ⚙️ Features

* REST API for model inference using FastAPI
* Multiple inference modes:

  * **Baseline**: Standard PyTorch execution
  * **Quantized**: Reduced precision (int8) model
  * **Batched**: Parallel inference on multiple inputs
* Built-in benchmarking system for latency tracking
* Modular design for extensibility

---

## Core Concepts Implemented

### 1. Model Serving

* Exposes trained model via REST API
* Handles real-time prediction requests

### 2. Quantization

* Converts model weights from float32 → int8
* Reduces memory footprint and computation cost
* Demonstrates trade-offs between speed and precision

### 3. Batching

* Processes multiple inputs simultaneously
* Improves throughput and system efficiency
* Reduces per-request overhead

### 4. Benchmarking

* Tracks latency across different inference modes
* Computes average latency and request counts

---

## Project Structure

```
ml-inference-engine/
│
├── app/
│   ├── main.py                # FastAPI entry point
│   ├── inference/
│   │   ├── engine.py         # Baseline inference
│   │   ├── quantized.py      # Quantized inference
│   │   ├── batched.py        # Batched inference
│   │
│   ├── utils/
│       └── benchmark.py      # Latency tracking
│
├── models/
│   ├── model.pth
│   ├── quantized_model.pth
│
├── scripts/
│   ├── train.py              # Model training
│   ├── quantize.py           # Model quantization
│
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Install dependencies

```
pip install -r requirements.txt
```

---

### 2. Run the API

```
uvicorn app.main:app --reload
```

---

### 3. Access API

Open:

```
http://127.0.0.1:8000/docs
```

---

## 🔌 API Endpoints

### `/predict` (POST)

Performs inference using selected mode.

#### Parameters:

| Name | Type   | Description                        |
| ---- | ------ | ---------------------------------- |
| mode | string | `baseline`, `quantized`, `batched` |

#### Example:

```
POST /predict?mode=batched
```

#### Response:

```
{
  "mode": "batched",
  "batch_size": 8,
  "latency": 0.02
}
```

---

### `/stats` (GET)

Returns benchmarking statistics.

```
{
  "baseline": {
    "avg_latency": 0.03,
    "num_requests": 5
  },
  "quantized": {
    "avg_latency": 0.05,
    "num_requests": 5
  }
}
```

---

## 📊 Performance Insights

| Mode      | Observation                            |
| --------- | -------------------------------------- |
| Baseline  | Stable inference with moderate latency |
| Quantized | Slight overhead for small models       |
| Batched   | Significant throughput improvement     |

### Key Takeaway:

Batching provides the most noticeable performance gain by reducing per-request overhead and improving parallelism.

---

##  Experimental Notes

* Quantization benefits are more pronounced in larger models
* For small models (like MNIST), quantization overhead may outweigh gains
* Batching is highly effective in high-throughput scenarios

---

## Future Work

* ONNX / TorchScript compilation
* GPU vs CPU benchmarking
* Load testing with concurrent requests
* Dynamic batching system
* Model versioning

---

## Author

Ark Abhyudaya
