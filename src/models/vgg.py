import torch.nn as nn


class SmallVGG(nn.Module):
    def __init__(self, conv_channels=(16, 32, 64), fc_size=128, num_classes=10, dropout=0.3):
        super().__init__()
        layers = []
        in_ch = 1
        for out_ch in conv_channels:
            layers.extend([
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        # 28 -> 14 -> 7 -> 3 (after 3 poolings)
        feat_size = conv_channels[-1] * 3 * 3
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_size, fc_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_size, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def create_vgg(config: dict) -> SmallVGG:
    model_cfg = config["models"]["vgg"]
    return SmallVGG(
        conv_channels=model_cfg["conv_channels"],
        fc_size=model_cfg["fc_size"],
        num_classes=config["data"]["num_classes"],
        dropout=model_cfg["dropout"],
    )
