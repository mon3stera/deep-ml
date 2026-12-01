import torch
import torch.nn as nn


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8))
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        return self.head(self.backbone(x))


def build_optimizer(model, base_lr, head_lr, freeze_backbone):
    # TODO: when freeze_backbone is True, set requires_grad = False on every
    #       backbone parameter and return SGD over the head only, at head_lr
    # TODO: otherwise return SGD with two param groups:
    #       backbone at base_lr first, then head at head_lr
    if not freeze_backbone:
        return torch.optim.SGD(
            [
                {"params": model.backbone.parameters(), "lr": base_lr},
                {"params": model.head.parameters(), "lr": head_lr},
            ],
            lr=base_lr,
        )
    else:
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False
        return torch.optim.SGD(
            [
                {"params": model.head.parameters(), "lr": head_lr},
            ],
            lr=head_lr,
        )
