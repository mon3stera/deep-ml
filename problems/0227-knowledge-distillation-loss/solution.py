import numpy as np

def softmax(x):
    x_maximum = np.max(x, axis=-1)
    e_x_sum = np.exp(x - x_maximum).sum()
    return np.exp(x - x_maximum) / e_x_sum

def kl(p_logits, q_logits):
    return (p_logits * np.log(p_logits / q_logits)).sum()

def distillation_loss(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    temperature: float = 1.0
) -> float:
    """
    Compute knowledge distillation loss.
    
    L = T^2 * KL(softmax(teacher/T) || softmax(student/T))
    
    Args:
        student_logits: Logits from student model
        teacher_logits: Logits from teacher model
        temperature: Softmax temperature
        
    Returns:
        Distillation loss value
    """
    # Your code here
    s_logits = softmax(student_logits / temperature)
    t_logits = softmax(teacher_logits / temperature)
    return (temperature ** 2 * kl(t_logits, s_logits)).item()