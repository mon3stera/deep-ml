import numpy as np

def softmax(a: np.ndarray) -> np.ndarray:
    a_maximum = np.max(a, axis=-1)
    e_a = np.exp(a - a_maximum)
    e_a_sum = e_a.sum()
    return np.exp(a - a_maximum) / (e_a_sum + 1e-10)

def temperature_sampling(logits: np.ndarray, temperature: float) -> list:
    """
    Compute temperature-scaled softmax probabilities from logits.
    
    Args:
        logits: 1D numpy array of raw model output scores
        temperature: float controlling distribution sharpness
    
    Returns:
        List of probabilities after temperature scaling
    """
    # Your code here
    logits = logits / (temperature + 1e-10)
    logits = softmax(logits)
    return logits.tolist()