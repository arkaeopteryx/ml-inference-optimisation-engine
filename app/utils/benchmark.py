latency_data = {
    "baseline": [],
    "quantized": []
}

def log_latency(mode, latency):
    latency_data[mode].append(latency)

def get_stats():
    stats = {}

    for mode in latency_data:
        if latency_data[mode]:
            avg = sum(latency_data[mode]) / len(latency_data[mode])
            stats[mode] = {
                "avg_latency": avg,
                "num_requests": len(latency_data[mode])
            }
        else:
            stats[mode] = {
                "avg_latency": 0,
                "num_requests": 0
            }

    return stats