import numpy as np

def calculate_matrix_mean(matrix: list[list[float]], mode: str) -> list[float]:
    matrix = np.array(matrix)

    if mode == "row":
        matrix = np.mean(matrix, axis=-1)
    else:
        matrix = np.mean(matrix, axis=0)
    
    return matrix.tolist()