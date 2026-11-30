# --- cell 1 ---
import numpy as np

def normalize(x):
    '''
    Apply normalization to a batch of feature vectors.
    
    Args:
        x: numpy array of shape (batch_size, features)
           Raw activations from a neural network layer
    
    Returns:
        numpy array of same shape (batch_size, features)
        Normalized activations
    
    Requirements:
        - Must not be the identity function
        - Must work on 2D arrays of any size
        - Must be deterministic
        - Must not produce NaN or Inf
        - Normalize across the LAST dimension (features)
    
    Hint: Modern LLMs use RMSNorm, which normalizes by the
    root mean square of the feature values. But you can
    implement any normalization you like!
    '''
    # TODO: Implement your normalization function
    bs, d = x.shape
    x_pow = x ** 2
    rms = np.sqrt(x_pow.sum(axis=-1, keepdims=True) / d + 1e-10)
    result = x / rms # Replace with your normalization
    
    return 3.0 * result