# --- cell 1 ---
import torch
import torch.nn as nn
import torch.optim as optim


class ResidualBlock(nn.Module):
    """Basic ResNet block: Conv -> BN -> ReLU -> Conv -> BN + Shortcut -> ReLU."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class TinyCNN(nn.Module):
    """Lightweight ResNet-style CNN for tiny single-channel images."""

    def __init__(self, img_size=8, n_classes=2):
        super().__init__()
        self.img_size = img_size

        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        self.layer1 = ResidualBlock(16, 16, stride=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.layer2 = ResidualBlock(16, 32, stride=1)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, n_classes)

        self._init_weights()

    def _init_weights(self):
        """Kaiming 初始化，加速 ReLU + ResNet 收敛。"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # Input shape: (N, 1, img_size, img_size)
        x = self.stem(x)
        x = self.layer1(x)
        if x.size(-1) >= 2 and x.size(-2) >= 2:
            x = self.pool(x)
        x = self.layer2(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def build_model(img_size=8, n_classes=2):
    """Return an instance of TinyCNN (ResNet-style nn.Module)."""
    return TinyCNN(img_size=img_size, n_classes=n_classes)


def train_model(model, train_x, train_y, epochs=15, lr=0.01, batch_size=32, seed=0):
    """Train model in place on CPU using AdamW and return the trained model."""
    torch.manual_seed(seed)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    n_samples = train_x.size(0)
    model.train()

    for _ in range(epochs):
        perm = torch.randperm(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() == 1 and n_samples > 1:
                continue

            bx = train_x[idx]
            by = train_y[idx]

            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        scheduler.step()

    model.eval()
    return model