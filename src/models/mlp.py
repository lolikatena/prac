import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_size=784, hidden_sizes=(128, 64), num_classes=10, dropout=0.2):
        super().__init__()
        layers = []
        prev_size = input_size
        for h in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_size = h
        layers.append(nn.Linear(prev_size, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)


def create_mlp(config: dict) -> MLP:
    model_cfg = config["models"]["mlp"]
    return MLP(
        input_size=28 * 28,
        hidden_sizes=model_cfg["hidden_sizes"],
        num_classes=config["data"]["num_classes"],
        dropout=model_cfg["dropout"],
    )
