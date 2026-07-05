import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.bn1(self.depthwise(x)))
        x = self.relu(self.bn2(self.pointwise(x)))
        return x


class SmallMobileNet(nn.Module):
    def __init__(self, channels=(16, 32, 64), fc_size=64, num_classes=10, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, channels[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(),
        )
        layers = []
        in_ch = channels[0]
        for out_ch in channels[1:]:
            layers.append(DepthwiseSeparableConv(in_ch, out_ch, stride=2))
            in_ch = out_ch
        self.blocks = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1], fc_size),
            nn.ReLU(),
            nn.Linear(fc_size, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x)
        return self.classifier(x)


def create_mobilenet(config: dict) -> SmallMobileNet:
    model_cfg = config["models"]["mobilenet"]
    return SmallMobileNet(
        channels=model_cfg["channels"],
        fc_size=model_cfg["fc_size"],
        num_classes=config["data"]["num_classes"],
        dropout=model_cfg["dropout"],
    )
