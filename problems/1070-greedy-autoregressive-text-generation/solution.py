import numpy as np

def generate_greedy(model, idx: list, max_new_tokens: int, context_size: int) -> list:
    # Your code here
    for _ in range(max_new_tokens):
        seq = np.array(idx[-context_size:])
        logits = model(seq[None, :])
        sampled = np.argmax(logits, axis=-1)
        idx.append(sampled[0, -1].item())
    return idx