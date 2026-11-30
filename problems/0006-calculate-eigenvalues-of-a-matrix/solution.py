import math

def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
    det = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    trace = matrix[0][0] + matrix[1][1]
    
    delta = trace * trace - 4 * det 

    lambda1 = (trace + math.sqrt(delta)) / 2
    lambda2 = (trace - math.sqrt(delta)) / 2
    return [lambda1, lambda2] 