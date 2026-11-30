import numpy as np
import math

def softmax(a):
    a_maximum = np.max(a, axis=-1, keepdims=True)
    e_a = np.exp(a - a_maximum)
    e_a_sum = e_a.sum(axis=-1, keepdims=True)
    return np.exp(a - a_maximum) / e_a_sum

def batched_causal_self_attention(X, W_query, W_key, W_value):
    """
    Batched causal self-attention.

    Args:
        X: nested list of shape (B, T, d_in)
        W_query, W_key, W_value: nested lists of shape (d_in, d_out)

    Returns:
        Nested list of shape (B, T, d_out) -- the context vectors.
    """
    # Your code here
    
    X, W_query, W_key, W_value = np.array(X), np.array(W_query), np.array(W_key), np.array(W_value)

    Q, K, V = X @ W_query, X @ W_key, X @ W_value

    _, T, d_k = Q.shape

    mask = np.triu(np.full((T, T), -np.inf), k=1)

    scores = Q @ K.swapaxes(-1, -2)
    scores = scores + mask
    scores = softmax(scores / math.sqrt(d_k))
    out = scores @ V
    return out.tolist()