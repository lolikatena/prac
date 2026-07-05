import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class SmallResNet(nn.Module):
    def __init__(self, num_blocks=(1, 1, 1), channels=(16, 32, 64), num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels[0], 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels[0])

        layers = []
        in_ch = channels[0]
        for i, (n_blocks, out_ch) in enumerate(zip(num_blocks, channels)):
            stride = 1 if i == 0 else 2
            for j in range(n_blocks):
                s = stride if j == 0 else 1
                layers.append(ResidualBlock(in_ch, out_ch, s))
                in_ch = out_ch
        self.res_layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.res_layers(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def create_resnet(config: dict) -> SmallResNet:
    model_cfg = config["models"]["resnet"]
    return SmallResNet(
        num_blocks=model_cfg["num_blocks"],
        channels=model_cfg["channels"],
        num_classes=config["data"]["num_classes"],
    )
