import numpy as np
import math
def calculate(latencies: list[float], p: float) -> float:
    if len(latencies) == 0:
        return 0.0
    k = len(latencies) - 1
    k = p * k
    lo = math.floor(k)
    up = math.ceil(k)
    return round(latencies[lo] + (k - lo) * (latencies[up] - latencies[lo]), 4)

def calculate_latency_percentiles(latencies: list[float]) -> dict[str, float]:
    """
    Calculate P50, P95, and P99 latency percentiles.
    
    Args:
        latencies: List of latency measurements
    
    Returns:
        Dictionary with keys 'P50', 'P95', 'P99' containing
        the respective percentile values rounded to 4 decimal places
    """
    # Your code here
    
    latencies.sort()
    return {
        "P50": calculate(latencies, 0.5),
        "P95": calculate(latencies, 0.95),
        "P99": calculate(latencies, 0.99),
    }