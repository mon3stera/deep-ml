import torch

def accumulated_step(model, micro_batches, optimizer, criterion):
    # TODO: zero grads, accumulate over micro-batches with proper scaling, step once, return mean loss
    optimizer.zero_grad()

    total_loss = 0
    for X, y in micro_batches:
        logits = model(X)
        loss = criterion(logits, y)
        loss = loss / len(micro_batches)
        loss.backward()
        total_loss += loss.item()

    optimizer.step()
    return total_loss
